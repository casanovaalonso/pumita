"""Randomize promoted layers within each projection type at the Fisher pilot's byte budget."""

from collections import Counter
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.artifact import export
from quant_amd.fisher import q4_blocks
from quant_amd.model import BUILD, Model, TYPE, ffn_key


def main():
    report = json.loads((BUILD / "Qwen3-8B-FisherPilot.json").read_text())
    source = Model(BUILD / "Qwen3-8B-SeqPilot.gguf", "cpu")
    teacher = Model(BUILD / "Qwen3-8B-BF16.gguf", "cpu")
    counts = Counter(k.split(".")[2][4:] for k in report["metrics"]["selected"])
    rng = random.Random(42)
    changes = {}
    for p, count in sorted(counts.items()):
        for layer in rng.sample(range(teacher.depth), count):
            key = ffn_key(layer, p)
            changes[key] = (TYPE.Q4_0, q4_blocks(teacher.weight(key)).numpy())
    path = BUILD / "Qwen3-8B-RandomPilot.gguf"
    export(source, path, "random-t2-q4", changes)
    assert path.stat().st_size == report["bytes"]
    print(sorted(changes))
    path.with_suffix(".json").write_text(
        json.dumps(dict(seed=42, selected=sorted(changes), bytes=path.stat().st_size), indent=2)
    )


if __name__ == "__main__":
    main()
