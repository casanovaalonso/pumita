"""One fixed development panel across STQ, H64 and importance-mixed Qwen4."""
import argparse
import json
from pathlib import Path
import sys

from qwen_bf16_encode import ROOT, digest
from qwen_caldera_eval import MODELS
from qwen_caldera_tasks import load_items, run
from qwen_mixed import LAB, allocate, layout
from qwen_task_data import EXPANDED_SHA, OUT
from qwen_task_report import compare

MIXED = LAB / "Qwen4-H64-Q4K.basalt"
FORK = ROOT / "build/caldera-fast"
ENGINE = FORK / "bin/basalt-mixed.exe"
INPUTS = OUT / "expanded/inputs.jsonl"


def evaluate(inputs, out, engine, models):
    for limit in (3, 178, None):
        for name in ("mixed", "stq", "h64"):
            folder = out/name
            # A resumed panel may have passed the initial protocol checks.
            if limit and (folder/"scores.jsonl").exists():
                if (folder/"scores.jsonl").read_bytes().count(b"\n") >= limit:
                    continue
            run(inputs, engine, models[name], folder, stop=limit, measure=limit != 3)
            if limit != 3:
                print(name, limit or 712, json.loads((folder/f"generation-{limit or 712}.json").read_bytes())["decode_tps"], flush=True)


def check_mixed():
    sys.path.insert(0, str(FORK/"tools"))
    from model_file import ModelFile
    ranking = LAB/"ranking.json"
    stq = ModelFile(str(MODELS["stq"]))
    expected = allocate(json.loads(ranking.read_bytes()), stq.section("experts")[1])
    pack = ModelFile(str(MIXED))
    info = json.loads(pack.read("meta"))["checkpoint"]["experts"]["allocation"]
    if (not pack.verify("meta") or not pack.verify("experts.layout")
            or info["ranking_sha256"] != digest(ranking)
            or any(info[k] != v for k, v in expected.items())
            or pack.read("experts.layout") != layout(expected)
            or pack.section("experts")[1] != expected["routed_bytes"]
            or MIXED.stat().st_size > MODELS["stq"].stat().st_size):
        raise ValueError("Mixed model differs from its allocation")
    for key in set(stq.sections) - {"experts", "experts.layout", "meta"}:
        if stq.sections[key][1:] != pack.sections[key][1:]:
            raise ValueError(f"Different shared section {key}")
    print(json.dumps(expected), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run the independent task panel on an idle adapter")
    parser.add_argument("--out", type=Path, default=LAB/"tasks")
    args = parser.parse_args()
    if digest(INPUTS) != EXPANDED_SHA:
        raise ValueError("Unexpected panel")
    items = load_items(INPUTS.read_bytes(), 512)
    print(f"{len(items)} items, {sum(len(x['tokens']) for x in items)} prefix tokens per model, "
          f"reader {digest(ENGINE)}", flush=True)
    if MIXED.exists():
        check_mixed()
    elif not args.run:
        print("Awaiting the mixed model")
    else:
        raise FileNotFoundError(MIXED)
    if args.run:
        evaluate(INPUTS, args.out, ENGINE, dict(MODELS, mixed=MIXED))
        print(json.dumps(compare(INPUTS, args.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
