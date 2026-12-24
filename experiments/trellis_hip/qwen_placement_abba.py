"""Compare expert order only, with the frozen Qwen4 H64 pack and reader."""
import argparse
import json
from pathlib import Path

import numpy as np

from qwen_decode_512 import (ENGINE, EVAL, MODELS, ROOT, WORK, digest, exclusive,
                             file_identity, rate, run, validate)

CONTROL = ENGINE.parents[1] / "data/profiles/qwen4exp-40x256.prof"
CONTROL_SHA = "ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b"


def check_profile(raw):
    if (len(raw) not in (40980, 81940) or
            np.frombuffer(raw, "<u4", count=5).tolist() != [1, 40, 256, 10240, 10240]):
        raise ValueError("Wrong Qwen4 profile header or length")
    pairs = np.frombuffer(raw, "<u2", offset=20, count=20480).reshape(-1, 2)
    if sorted(map(tuple, pairs)) != [(l, e) for l in range(40) for e in range(256)]:
        raise ValueError("Missing or repeated expert")
    if len(raw) == 81940:
        inverse = np.frombuffer(raw, "<u4", offset=40980).reshape(40, 256)
        if not np.array_equal(inverse[pairs[:, 0], pairs[:, 1]], np.arange(len(pairs))):
            raise ValueError("Expert inverse ranks disagree with the slot order")


def check_cache(log, profile):
    # The percentage in the final tier summary rounds to a whole number.
    if (f"profile {profile}: 10240 ranked pairs" not in log or
            "pre-filled 10240 of 10240 slots from the profile" not in log or
            "token graph hit path: 10240 resident experts," not in log):
        raise ValueError("Wrong profile or incomplete expert cache")


def compare_tokens(expected, other):
    for key in ("model", "model_sha256", "engine_sha256", "eval_sha256"):
        if other[key] != expected[key]:
            raise ValueError(f"Different {key}")
    if other["model"] != "h64" or len(other["runs"]) != 4:
        raise ValueError("Expected four H64 prompts")
    for i, (a, b) in enumerate(zip([expected["warmup"], *expected["runs"]],
                                    [other["warmup"], *other["runs"]], strict=True)):
        validate(b, 512 if i else 64)
        if b["tokens"] != a["tokens"] or b["protocol"][6:8] != ["0", "0"]:
            raise ValueError(f"Changed tokens or speculative execution in request {i}")


def summarize(legs):
    if len(legs) != 4:
        raise ValueError("Incomplete ABBA")
    for leg in legs:
        compare_tokens(legs[0], leg)
    def pooled(a, b):
        rows = a["runs"] + b["runs"]
        return dict(tokens=sum(r["generated"] for r in rows), decode_tps=rate(rows),
                    prompt_decode_tps=[rate(list(pair)) for pair in zip(a["runs"], b["runs"])],
                    prefill_tps=1000 * sum(r["prompt"] for r in rows) / sum(r["prefill_ms"] for r in rows))
    control = pooled(legs[0], legs[3])
    candidate = pooled(legs[1], legs[2])
    return dict(control=control, candidate=candidate,
                decode_gain_pct=100 * (candidate["decode_tps"] / control["decode_tps"] - 1))


def order(control, candidate):
    if control == candidate:
        raise ValueError("Control and candidate must differ")
    return control, candidate, candidate, control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--control", type=Path, default=CONTROL)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    control = args.control.resolve()
    profiles = order(control, candidate)
    folder = args.out.resolve()
    pack = MODELS["h64"]
    corpus = WORK / "corpus/eval.i32"
    manifest = json.loads((ROOT / "build/qwen4-importance/tasks/h64/run.json").read_bytes())
    files = [ENGINE, pack, control, candidate, corpus]
    with exclusive():
        ids = file_identity(files)
        check_profile(control.read_bytes())
        check_profile(candidate.read_bytes())
        if candidate.read_bytes()[20:40980] == control.read_bytes()[20:40980]:
            raise ValueError("Candidate has the control order")
        print("Checking input hashes", flush=True)
        if (digest(corpus) != EVAL or (control == CONTROL and digest(control) != CONTROL_SHA) or
                digest(ENGINE) != manifest["engine_sha256"] or digest(pack) != manifest["model_sha256"]):
            raise ValueError("Control files changed")
        prompts = np.fromfile(corpus, dtype="<i4").reshape(2048, 256)[:5, :128]
        folder.mkdir(exist_ok=False)
        legs = []
        for i, profile in enumerate(profiles, start=1):
            leg = f"{i:02}-h64-{'A' if profile == control else 'B'}"
            run(folder, leg, prompts, manifest, profile=profile)
            if file_identity(files) != ids:
                raise RuntimeError("Inputs changed during benchmark")
            log = (folder / f"{leg}.log").read_text(errors="replace")
            check_cache(log, profile)
            legs.append(json.loads((folder / f"{leg}.json").read_bytes()))
            compare_tokens(legs[0], legs[-1])
        result = summarize(legs)
        result.update(control_sha256=digest(control), candidate_sha256=digest(candidate))
        report = json.dumps(result, indent=2)
        with (folder / "summary.json").open("x", encoding="utf-8") as out:
            out.write(report + "\n")
        print(report)


if __name__ == "__main__":
    main()
