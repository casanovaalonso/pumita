"""Greedy regression of the five requests from the H64 silent-zero incident."""
from hashlib import file_digest, sha256
import json
import math
import re
from pathlib import Path
import struct
import subprocess
from threading import Timer

FIXTURE = Path(__file__).with_suffix(".json")
FIXTURE_SHA256 = "e3387c8f6d0463020b798d837ba90a243eae47882f35681bd7badc238941fcba"


def cases():
    raw = FIXTURE.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Unexpected regression fixture")
    return json.loads(raw)


def checked_reply(case, ids, done):
    n = case["length"]
    if len(ids) != n or not all(0 <= i < 248320 for i in ids):
        raise ValueError(f"{case['name']}: wrong generation length or out-of-range ID")
    if not any(ids):
        raise ValueError(f"{case['name']}: all-zero generation")
    if (len(done) != 17 or done[:3] != ["DONE", str(n), "128"] or
            done[5:9] != ["length", "0", "0", "0"] or done[14:] != ["128", "0", str(n)] or
            not all(math.isfinite(float(x)) and float(x) > 0 for x in done[3:5])):
        raise ValueError(f"{case['name']}: unexpected DONE {done}")
    digest = sha256(struct.pack(f"<{n}i", *ids)).hexdigest()
    if digest != case["sha256"]:
        raise ValueError(f"{case['name']}: output mismatch {digest}")
    return dict(name=case["name"], count=n, sha256=digest)


def exercise(child, raw):
    def read():
        line = child.stdout.readline()
        raw.write(line)
        fields = line.decode(errors="replace").split()
        if not fields or fields[0].startswith("ERR"):
            raise ValueError(f"Unexpected server response {line!r}")
        return fields

    def send(command):
        child.stdin.write((command+"\n").encode("ascii"))
        child.stdin.flush()

    info = []
    while True:
        fields = read()
        if fields[0] == "READY":
            break
        if fields[0] in ("DONE", "T"):
            raise ValueError("Response before READY")
        info.extend(fields)
    if fields != ["READY", "1024", "stop"] or not {
            "quant=Trellis-H64-2.25", "expert_slots=10240", "spill_experts=0", "spec=1"
    }.issubset(info):
        raise ValueError("Expected fully resident H64 and single-token windows")
    results = []
    for case in cases():
        send(f"GEN {case['length']} temperature=0 " + ",".join(map(str, case["prompt"])))
        ids = []
        while True:
            fields = read()
            if fields[0] == "DONE":
                results.append(checked_reply(case, ids, fields))
                break
            if fields[0] == "T" and len(fields) == 2:
                ids.append(int(fields[1]))
                if len(ids) > case["length"]:
                    raise ValueError("Extra generated token")
            elif fields != ["RESUME", "0"] and fields != ["REUSED", "0"] and fields[0] != "PP":
                raise ValueError(f"Unexpected fields {fields}")
    send("QUIT")
    tail = child.stdout.read()
    raw.write(tail)
    if tail.strip() or child.wait() != 0:
        raise ValueError("Unexpected output or exit after QUIT")
    return results


def valid_runtime(versions, legacy):
    # Caldera prints the HIP integer using CUDA's /1000 and /10 formatting.
    if legacy:
        return versions == ["60450.10"]
    return len(versions) == 1 and re.fullmatch(r"702\d{2}\.\d{1,2}", versions[0]) is not None


def smoke(argv, cwd, env, out, *, legacy=False):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, argv=argv, cwd=str(cwd), visible=env["HIP_VISIBLE_DEVICES"],
                  fixture_sha256=FIXTURE_SHA256)
    try:
        with Path(argv[0]).open("rb") as f:
            report["engine_sha256"] = file_digest(f, "sha256").hexdigest()
        with (out/"server.err").open("xb") as err, (out/"server.out").open("xb") as raw, \
                subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=err) as child:
            timer = Timer(300, child.kill)
            timer.start()
            try:
                report["requests"] = exercise(child, raw)
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()
                report["exit"] = child.wait()
        log = (out/"server.err").read_text(errors="replace")
        versions = re.findall(r"/ runtime (\d+\.\d+)\b", log)
        report["runtime"] = versions
        if not valid_runtime(versions, legacy):
            raise ValueError(f"Unexpected HIP runtime: {versions}")
        if not all(s in log for s in ("9070 XT", "10240 ranked pairs", "10240 resident experts")):
            raise ValueError("Missing card, profile or residency evidence")
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        (out/"result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("H64 parity passed for 5 requests and 2112 token IDs")
    return 0
