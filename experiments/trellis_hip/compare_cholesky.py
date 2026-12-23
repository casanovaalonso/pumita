"""Profile tiled FP64 variants on the frozen Ember moments and weights."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from compare_layers import checked
from ember_multi import ROOT, load, profile
from hip_resident import resident
from qwen3_trellis import levels


def run(build):
    reference = json.loads(Path("results/trellis-amd/ember-multi.json").read_bytes())
    variants = ("control", "solve", "update", "both")
    files = {key: build / f"chol-p{i}" / "trellis_tiled.dll" for i, key in enumerate(variants)}
    report = {"dll": {k: sha256(v.read_bytes()).hexdigest() for k, v in files.items()}}
    if len(set(report["dll"].values())) != 4:
        raise ValueError("Build four distinct kernel variants")
    for layer in (1, 2, 3):
        for key in ("first", "last"):
            data = checked(load(layer, key), reference, key, layer)
            case = reference[str(layer)][key]
            out = report[f"{layer}-{key}"] = dict(inputs=case["inputs"], packed_lower=case["reference"])
            shift = (layer-1 + (key == "last")) % len(variants)
            order = variants[shift:]+variants[:shift]
            for label in order:
                with resident(files[label], *data, levels()) as bank:
                    out[label] = profile(bank, tuple(case["reference"]))
    for key in ("first", "last"):
        report[key] = {label: {stage: median(report[f"{i}-{key}"][label]["median_ms"][stage]
                                            for i in (1, 2, 3)) for stage in ("panel", "solve", "update")}
                       for label in variants}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT)
    print(json.dumps(run(parser.parse_args().build), indent=2, allow_nan=False))
