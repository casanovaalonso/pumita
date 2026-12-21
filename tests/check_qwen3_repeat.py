"""Replay a recorded stage in isolation and require identical serialized weights."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from qwen3_mmlu import BUILD, ROOT, digest


def replay(name):
    manifest = json.loads((ROOT / "results/trellis-amd/qwen3-optimize-pilot.json").read_text())
    reference = manifest[name]
    config = reference["run"]["settings"]
    stage = config["stage"]
    source = BUILD / config["source"]
    if digest(source) != manifest[reference["parent"]]["sha256"]:
        raise ValueError("Different input model")
    if digest(BUILD / "qwen3-sum/ids.npy") != reference["run"]["ids_sha256"]:
        raise ValueError("Different calibration windows")
    options = ["windows", "length"]
    if stage in ("distill", "joint"):
        options += ["steps", "lr", "dev"]
    if stage in ("sequential", "joint"):
        options += ["layers", "rows"]
    if stage == "sequential":
        options += ["carry", "viterbi"]
    if stage == "fisher":
        options.append("ffn_bpw")
    with tempfile.TemporaryDirectory(dir=BUILD, prefix="check-qwen3-") as work:
        root = Path(work).resolve()
        if root.parent != BUILD.resolve() or not root.name.startswith("check-qwen3-"):
            raise ValueError("Invalid replay directory")
        output = root / "replay.gguf"
        args = [
            sys.executable,
            "-B",
            "-u",
            ROOT / "tools/qwen3_optimize.py",
            stage,
            output,
            "--source",
            source,
        ]
        for k in options:
            v = config[k]
            if v is None or v is False:
                continue
            args.append("--" + k.replace("_", "-"))
            if v is not True:
                args.extend(map(str, v if isinstance(v, list) else [v]))
        env = dict(os.environ, OPENBLAS_NUM_THREADS="6", OMP_NUM_THREADS="6")
        subprocess.run(args, cwd=ROOT, env=env, check=True)
        result = digest(output)
        if result != reference["sha256"]:
            raise AssertionError(f"Different GGUF SHA256 for {name}: {result}")
        print(name, "replay matched", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["KLpilot", "SeqPilot", "FisherPilot", "JointPilot"])
    replay(parser.parse_args().name)
