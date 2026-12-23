"""Grade full Ember code predictions with one disposable Linux container per item.

Preload IMAGE with docker pull. Only use a local Docker Engine. No source
files or credentials are mounted. This is isolation for benchmark sampling,
not a defense against deliberately adversarial container exploits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import uuid


ROOT = Path("build/ember-2b")
ENGINE = "npipe:////./pipe/dockerDesktopLinuxEngine" if os.name == "nt" else "unix:///var/run/docker.sock"
IMAGE = "python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14"
# Match Ember's gen_eval.py and mbpp_eval.py (Apache-2.0). These filters
# preserve the benchmark scoring policy. Isolation is independent of them.
PATTERN = (r"\b(os|sys|subprocess|shutil|socket|pathlib|ctypes|importlib|signal|multiprocessing|threading)\b"
           r"|__import__|\bopen\s*\(|\beval\s*\(|\bexec\s*\(|rmtree|unlink")
GUEST = """
import os, signal, sys
source = sys.stdin.buffer.read()
signal.alarm(10)
try:
    exec(compile(source, '<string>', 'exec'), {'__name__': '__main__'})
except BaseException:
    os._exit(41)
os._exit(42)
"""


def unsafe(task, completion):
    pattern = PATTERN if task == "humaneval" else PATTERN.replace("(os|sys|", "(os|")
    return bool(re.search(pattern, completion))


def isolated(program):
    name = "ember-grade-" + uuid.uuid4().hex
    cmd = ["docker", "--host", ENGINE, "run", "--rm", "-i", "--name", name, "--pull=never",
           "--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
           "--security-opt=no-new-privileges", "--log-driver=none",
           "--pids-limit=4", "--cpus=1", "--memory=256m", "--memory-swap=256m",
           "--ulimit=cpu=10:11", "--ulimit=nofile=64:64", "--ulimit=core=0:0",
           IMAGE, "python", "-I", "-B", "-c", GUEST]
    try:
        code = subprocess.run(cmd, input=program.encode(), timeout=30,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        subprocess.run(["docker", "--host", ENGINE, "rm", "-f", name], timeout=15, check=False)
        raise
    if code in (41, 42, 137, 142, 152):
        return {41: "fail", 42: "pass", 137: "resource", 142: "timeout", 152: "timeout"}[code]
    raise RuntimeError(f"Unexpected Docker status {code}. Check the engine and image {IMAGE}")


def align(task, data, rows):
    ordered = sorted(rows, key=lambda x: x["i"])
    if len(ordered) != len(data):
        raise ValueError("Incomplete predictions")
    for i, (row, item) in enumerate(zip(ordered, data, strict=True)):
        if (row["task"] != task or row["i"] != i or row["task_id"] != item["task_id"]
                or not isinstance(row["completion"], str)):
            raise ValueError(f"Invalid prediction at {i}")
    return ordered


def evaluate(task, folder, data_root, workers):
    human = task == "humaneval"
    subset = "openai_humaneval" if human else "full"
    raw = (data_root / task / subset / "test-00000-of-00001.jsonl").read_bytes()
    predictions = (folder / f"{task}.jsonl").read_bytes()
    data = [json.loads(line) for line in raw.splitlines()]
    ids = [f"HumanEval/{i}" for i in range(164)] if human else list(range(11, 511))
    if [d["task_id"] for d in data] != ids:
        raise ValueError("Unexpected benchmark split or order")
    rows = align(task, data, [json.loads(line) for line in predictions.splitlines()])
    if len({(row["model"], row["run"]) for row in rows}) != 1:
        raise ValueError("Mixed prediction runs")
    output = folder / f"{task}.grades.json"
    if output.exists():
        raise FileExistsError(output)

    def grade(i):
        item, completion = data[i], rows[i]["completion"]
        if unsafe(task, completion):
            return "unsafe"
        if human:
            program = item["prompt"] + completion + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
        else:
            program = item["test_setup_code"] + "\n" + completion + "\n\n" + "\n".join(item["test_list"]) + "\n"
        return isolated(program)

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, status in zip(ids, pool.map(grade, range(len(data))), strict=True):
            results[key] = status
            if len(results) % 50 == 0:
                print(task, len(results), "/", len(data), flush=True)
    passed = list(results.values()).count("pass")
    summary = dict(task=task, n=len(data), passed=passed, pass_at_1=passed/len(data),
                   not_run_unsafe=list(results.values()).count("unsafe"), image=IMAGE,
                   model=rows[0]["model"], run=rows[0]["run"], data_sha256=sha256(raw).hexdigest(),
                   predictions_sha256=sha256(predictions).hexdigest())
    with output.open("x", encoding="utf-8") as f:
        json.dump(dict(summary, grades=results), f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["humaneval", "mbpp"])
    parser.add_argument("--folder", type=Path, default=ROOT / "generated")
    parser.add_argument("--data", type=Path, default=ROOT / "benchdata")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
    args = parser.parse_args()
    evaluate(args.task, args.folder, args.data, args.workers)
