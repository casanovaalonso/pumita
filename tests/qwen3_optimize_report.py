"""Audit published paired metrics against GGUF hashes, prompts and raw predictions."""

import json
import numpy as np
from check_qwen3_mmlu import exact_mcnemar
from qwen3_mmlu import ROOT, BUILD, compare, digest
from qwen3_calibration_scale import paired
from qwen3_quality import OUT

RESULTS = ROOT / "results/trellis-amd"


def read(name):
    return json.loads((RESULTS / name).read_text())


def main():
    pilot = read("qwen3-optimize-pilot.json")
    original = read("qwen3-mmlu-256.json")
    models = original["models"].copy()
    output = {"mmlu": {}, "ppl": {}}
    for mode in ("FisherPilot", "JointPilot"):
        folder = BUILD / f"qwen3-mmlu-256-{mode}"
        report = read(f"qwen3-mmlu-256-{mode}.json")
        assert report["baseline_sha256"] == digest(RESULTS / "qwen3-mmlu-256.json")
        assert digest(folder / "inputs.txt") == original["inputs_sha256"]
        for key in ("rows", "gold", "inputs_sha256", "dataset_sha256"):
            assert original[key] == report[key]
        item = report["models"][mode]
        assert item["gguf_sha256"] == pilot[mode]["sha256"]
        raw = np.loadtxt(folder / f"{mode}.txt")
        assert raw.shape == (256, 5) and np.isfinite(raw).all()
        np.testing.assert_array_equal(raw[:, 0], report["rows"])
        pred = raw[:, 1:].argmax(1)
        np.testing.assert_array_equal(pred, item["pred"])
        assert (pred == original["gold"]).sum() == item["correct"]
        models[mode] = item
        output["mmlu"][mode] = {}
        for reference in ("BF16", "Joint", "FisherPilot"):
            if mode == reference:
                continue
            stats = compare(models, original["gold"], reference, mode)
            stats["p_exact"] = exact_mcnemar(stats["lost"], stats["gained"])
            output["mmlu"][mode][reference] = stats
    base = read("qwen3-joint-quality.json")
    ppl = read("qwen3-optimize-ppl.json")
    random = read("qwen3-fisher-control-ppl.json")
    for path in (OUT / "heldout.txt", ROOT / "refs/qwen3-ppl/README.md.fixture"):
        name = path.name.removesuffix(".fixture")
        for key in ("sha256", "chunks", "ub"):
            assert ppl[name][key] == random[name][key] == base[name][key]
        assert digest(path) == base[name]["sha256"]
        scores = {**ppl[name]["results"], **random[name]["results"], "Joint": base[name]["Joint"]}
        output["ppl"][name] = {}
        for mode, reference in [
            ("KLpilot", "Joint"),
            ("SeqPilot", "KLpilot"),
            ("FisherPilot", "SeqPilot"),
            ("FisherPilot", "RandomPilot"),
            ("JointPilot", "FisherPilot"),
        ]:
            stats = paired(
                OUT / f"{path.stem}-{mode}.log",
                OUT / f"{path.stem}-{reference}.log",
                base[name]["chunks"],
            )
            ratio = scores[mode]["ppl"] / scores[reference]["ppl"]
            np.testing.assert_allclose(np.exp(np.mean(stats["delta_nll_approx"])), ratio, rtol=2e-5)
            output["ppl"][name][mode + " vs " + reference] = dict(
                change_pct=100 * (ratio - 1), blocks_improved=stats["blocks_improved"]
            )
    print(json.dumps(output, indent=2))
    (RESULTS / "qwen3-optimize-pairs.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
