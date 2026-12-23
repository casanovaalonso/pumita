"""Audit the measured layer artifacts before exporting a small paired report."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, mean
from math import isclose

from qwen_layer import TRAIN, TEST, WIDTH, MID, N, NAMES, SIZE, TRACE_SHA


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(root, trace_dir):
    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    manifest = json.loads((trace_dir / "manifest.json").read_text())
    verify(len(manifest) == (TRAIN + TEST) // 256, "Incomplete trace manifest")
    digests = [sha256((trace_dir / f"{i}.txt").read_bytes()).hexdigest() for i in range(len(manifest))]
    verify(len(set(digests)) == len(manifest) and digests == [v["sha256"] for v in manifest],
           "Repeated or changed capture sources")
    result = {"hardware": "RX 9070 XT, Windows x64, HIP SDK 6.4, gfx1201", "layer": 33,
              "train_tokens": TRAIN, "eval_tokens": TEST, "trace_sha256": TRACE_SHA,
              "source_manifest_sha256": sha256((trace_dir / "manifest.json").read_bytes()).hexdigest(),
              "sushi": "28daacddf390e6a8be8b6a2a53c8b18a101247b7",
              "caldera": "52bef0b1751db3b2adfcc7ad9a484d63db241ffb"}
    controls = read("our-one")
    one = controls["experts"][0]
    jobs = [json.loads(s) for s in (root / "stq-layer-jobs.jsonl").read_text().splitlines()]
    verify(len(jobs) == 3 * N, "Incomplete Sushi layer")
    for tag, size in (("our", SIZE), ("stq", SIZE + 2 * (WIDTH + MID))):
        timing, quality = read(tag + "-layer"), read(tag + "-layer-quality")
        verify(quality.pop("experts") == list(range(N)), "Missing experts")
        timing.pop("experts", None)
        verify(quality.pop("trace_sha256") == TRACE_SHA and quality["train_routes"] == TRAIN * 8
               and quality["test_routes"] == TEST * 8, "Unexpected routes")
        for field in ("model", "model_bytes", "reference_sha256", "routes_sha256", "bank_sha256"):
            value = quality.pop(field)
            verify(result.setdefault(field, value) == value, f"Different {field}")
        payload = (root / (tag + "-layer.bin")).read_bytes()
        verify(len(payload) == timing["bytes"] == quality.pop("bytes") == 3 * N * size and
               sha256(payload).hexdigest() == timing["sha256"] == quality.pop("sha256"), "Wrong payload")
        sample = payload[3 * one * size : 3 * (one + 1) * size]
        if tag == "our":
            verify(sample == (root / "our-one.bin").read_bytes(), "Batched/individual mismatch")
            timing["median_seconds"] = median(timing["seconds"])
        else:
            cpu = b"".join((root / "one" / f"cpu-{name}.bin").read_bytes() for name in NAMES)
            verify(sample == cpu, "Sushi CPU/HIP mismatch")
            for i, job in enumerate(jobs):
                raw = payload[i * size:(i + 1) * size]
                verify((job["expert"], job["name"]) == (i // 3, NAMES[i % 3])
                       and job["quant_us"] > 0 and sha256(raw).hexdigest() == job["sha256"], "Bad STQ job")
            verify(timing["seconds"] == sum(j["quant_us"] for j in jobs) / 1e6, "Wrong STQ time")
            timing["seconds_by_projection"] = {
                name: sum(j["quant_us"] for j in jobs if j["name"] == name) / 1e6 for name in NAMES}
            timing["one_seconds"] = sum(j["quant_us"] for j in jobs if j["expert"] == one) / 1e6
        timing.update(one_sha256=sha256(sample).hexdigest(), bpw=8 * size / (WIDTH * MID))
        quality["mean_window_relative_l2"] = mean(quality["window_relative_l2"])
        result[tag] = dict(timing=timing, quality=quality)
    result["control_expert"] = one
    result["our_control_seconds"] = controls["seconds"]
    a, b = [result[t]["quality"]["window_relative_l2"] for t in ("our", "stq")]
    verify(len(a) == len(b) == TEST // 256, "Missing windows")
    result["our_lower_error_windows"] = sum(u < v for u, v in zip(a, b))
    result["tied_windows"] = sum(u == v for u, v in zip(a, b))
    shares = result["reference_energy_share"] = result["stq"]["quality"].pop("reference_energy_share")
    for tag in ("our", "stq"):
        q = result[tag]["quality"]
        verify(q.pop("reference_energy_share", shares) == shares, "Reference energy mismatch")
        weighted = sum(e * e * w for e, w in zip(q["window_relative_l2"], shares, strict=True))
        verify(isclose(weighted, q["routed"]["relative_l2"] ** 2), "Invalid global error")
    result["window_sources"] = [s["source"] if s["domain"] == "text" else s["domain"]
                                for s in manifest[TRAIN // 256:]]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    report = summarize(opts.root, opts.trace_dir)
    opts.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
