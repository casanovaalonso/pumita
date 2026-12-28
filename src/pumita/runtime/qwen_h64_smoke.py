"""Greedy regression of the five requests from the H64 silent-zero incident."""

import json
import math
import re
import struct
import subprocess
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Event, Timer
from time import perf_counter

from ..storage import loads

FIXTURE = Path(__file__).with_suffix(".json")
FIXTURE_SHA256 = "e3387c8f6d0463020b798d837ba90a243eae47882f35681bd7badc238941fcba"
D275_FIXTURE = Path(__file__).with_name("qwen_h64_smoke_d275.json")
D275_FIXTURE_SHA256 = "04c0a489e8125ee6b5893740df01730363867805357b7dd97626d17ccb2b5601"


def cases(pack="uniform"):
    if pack not in ("uniform", "d275"):
        raise ValueError("Unknown smoke pack")
    fixture, expected = (
        (FIXTURE, FIXTURE_SHA256) if pack == "uniform" else (D275_FIXTURE, D275_FIXTURE_SHA256)
    )
    raw = fixture.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected regression fixture")
    return loads(raw)


class ParityError(ValueError):
    """A failed request with machine-readable, zero-based parity evidence."""

    def __init__(self, message, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(message + ": " + json.dumps(diagnostic, sort_keys=True))


class EngineEOF(ValueError):
    """The engine closed stdout before completing the protocol."""


def ids_sha256(ids):
    try:
        return sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
    except (struct.error, OverflowError):
        return None


def authenticated_history(source, *, pack="uniform"):
    """Read optional ID evidence; the preserved fixture remains the oracle."""
    path = Path(source)
    if path.is_dir():
        path = path / "server.out"
    requests, ids = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0] == "T":
            if len(fields) != 2:
                raise ValueError("Malformed historical token")
            ids.append(int(fields[1]))
        elif fields and fields[0] == "DONE":
            requests.append(ids)
            ids = []
    fixture = cases(pack)
    if ids or len(requests) != len(fixture):
        raise ValueError("Incomplete historical stdout")
    for case, ids in zip(fixture, requests):
        if (
            len(ids) != case["length"]
            or not all(0 <= i < 248320 for i in ids)
            or ids_sha256(ids) != case["sha256"]
        ):
            raise ValueError(f"Unauthenticated historical IDs: {case['name']}")
    return {case["name"]: ids for case, ids in zip(fixture, requests)}


def parity_diagnostic(case, ids, expected_ids=None):
    n = case["length"]
    if expected_ids is not None and (len(expected_ids) != n or ids_sha256(expected_ids) != case["sha256"]):
        raise ValueError(f"Unauthenticated historical IDs: {case['name']}")
    first = None
    if expected_ids is not None:
        for step in range(max(len(ids), n)):
            observed = ids[step] if step < len(ids) else None
            expected = expected_ids[step] if step < n else None
            if observed != expected:
                first = dict(step=step, observed_id=observed, expected_id=expected)
                break
    return dict(
        name=case["name"],
        observed_count=len(ids),
        expected_count=n,
        sha256=ids_sha256(ids),
        expected_sha256=case["sha256"],
        all_zero=bool(ids) and not any(ids),
        first_length_error=min(len(ids), n) if len(ids) != n else None,
        historical_ids_available=expected_ids is not None,
        first_difference=first,
    )


def checked_reply(case, ids, done, expected_ids=None):
    n = case["length"]
    diagnostic = parity_diagnostic(case, ids, expected_ids)
    if len(ids) != n or not all(0 <= i < 248320 for i in ids):
        raise ParityError(f"{case['name']}: wrong generation length or out-of-range ID", diagnostic)
    if not any(ids):
        raise ParityError(f"{case['name']}: all-zero generation", diagnostic)
    if (
        len(done) != 17
        or done[:3] != ["DONE", str(n), "128"]
        or done[5:9] != ["length", "0", "0", "0"]
        or done[14:] != ["128", "0", str(n)]
        or not all(math.isfinite(float(x)) and float(x) > 0 for x in done[3:5])
    ):
        raise ParityError(f"{case['name']}: unexpected DONE {done}", diagnostic)
    digest = diagnostic["sha256"]
    if digest != case["sha256"]:
        raise ParityError(f"{case['name']}: output mismatch {digest}", diagnostic)
    return dict(name=case["name"], count=n, sha256=digest)


def exercise(child, raw, historical_stdout=None, *, pack="uniform", load_only=False, timings=None, start=None):
    history = authenticated_history(historical_stdout, pack=pack) if historical_stdout is not None else {}

    def read():
        line = child.stdout.readline()
        raw.write(line)
        if not line:
            raise EngineEOF("Engine closed stdout before completing the protocol")
        fields = line.decode(errors="replace").split()
        if not fields or fields[0].startswith("ERR"):
            raise ValueError(f"Unexpected server response {line!r}")
        return fields

    def send(command):
        child.stdin.write((command + "\n").encode("ascii"))
        child.stdin.flush()

    info = []
    while True:
        fields = read()
        if fields[0] == "READY":
            break
        if fields[0] in ("DONE", "T"):
            raise ValueError("Response before READY")
        if fields[0] == "INFO":
            info.extend(fields[1:])
    quant = {"uniform": "Trellis-H64-2.25", "d275": "Trellis-H64-Mixed-Down"}.get(pack)
    expected = dict(quant=quant, expert_slots="10240", spill_experts="0", spec="1")
    values = {key: set() for key in expected}
    for item in info:
        key, sep, value = item.partition("=")
        if sep and key in values:
            values[key].add(value)
    if (
        quant is None
        or fields != ["READY", "1024", "stop"]
        or any(values[key] != {value} for key, value in expected.items())
    ):
        raise ValueError("Expected fully resident H64 and single-token windows")
    if timings is not None:
        timings["startup_seconds"] = perf_counter() - start
    results = []
    for case in (() if load_only else cases(pack)):
        sent = perf_counter()
        first = None
        send(f"GEN {case['length']} temperature=0 " + ",".join(map(str, case["prompt"])))
        ids = []
        while True:
            fields = read()
            if fields[0] == "DONE":
                finished = perf_counter()
                row = checked_reply(case, ids, fields, history.get(case["name"]))
                if timings is not None:
                    row.update(
                        prefill_seconds=float(fields[3]) / 1000,
                        decode_seconds=float(fields[4]) / 1000,
                        first_token_seconds=first - sent,
                        response_seconds=finished - sent,
                    )
                results.append(row)
                break
            if fields[0] == "T" and len(fields) == 2:
                if first is None:
                    first = perf_counter()
                ids.append(int(fields[1]))
                if len(ids) > case["length"]:
                    raise ParityError(
                        "Extra generated token", parity_diagnostic(case, ids, history.get(case["name"]))
                    )
            elif fields != ["RESUME", "0"] and fields != ["REUSED", "0"] and fields[0] != "PP":
                raise ValueError(f"Unexpected fields {fields}")
    send("QUIT")
    tail = child.stdout.read()
    raw.write(tail)
    if tail.strip() or child.wait() != 0:
        raise ValueError("Unexpected output or exit after QUIT")
    return results


def valid_runtime(versions):
    # Caldera prints the HIP integer using CUDA's /1000 and /10 formatting.
    return versions == ["70253.21"]


def smoke(argv, cwd, env, out, historical_stdout=None, *, pack="uniform", load_only=False):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        passed=False,
        argv=argv,
        cwd=str(cwd),
        visible=env["HIP_VISIBLE_DEVICES"],
        mode="load" if load_only else "regression",
        pack=pack,
    )
    if not load_only:
        report["fixture_sha256"] = FIXTURE_SHA256 if pack == "uniform" else D275_FIXTURE_SHA256
    timed_out = Event()
    try:
        with Path(argv[0]).open("rb") as f:
            report["engine_sha256"] = file_digest(f, "sha256").hexdigest()
        start = perf_counter()
        with (
            (out / "server.err").open("xb") as err,
            (out / "server.out").open("xb") as raw,
            subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err
            ) as child,
        ):
            def terminate_on_timeout():
                if child.poll() is None:
                    timed_out.set()
                    child.kill()

            timer = Timer(300, terminate_on_timeout)
            timer.start()
            try:
                report["requests"] = exercise(
                    child, raw, historical_stdout, pack=pack, load_only=load_only, timings=report, start=start
                )
            except EngineEOF:
                # EOF can precede process termination; briefly allow its real exit code to arrive.
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                raise
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()
                report["exit"] = child.wait()
        log = (out / "server.err").read_text(errors="replace")
        versions = re.findall(r"/ runtime (\d+\.\d+)\b", log)
        report["runtime"] = versions
        if not valid_runtime(versions):
            raise ValueError(f"Unexpected HIP runtime: {versions}")
        if not all(s in log for s in ("9070 XT", "10240 ranked pairs", "10240 resident experts")):
            raise ValueError("Missing card, profile or residency evidence")
        report["passed"] = True
    except Exception as exc:
        detail = str(exc)
        if timed_out.is_set():
            detail = f"Engine timed out after 300 seconds: {detail}"
        err_path = out / "server.err"
        if err_path.is_file():
            with err_path.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 8192))
                stderr = stream.read().decode(errors="replace").strip()
            if stderr:
                detail += f"\nEngine stderr (last 8192 bytes):\n{stderr}"
        if "exit" in report:
            detail += f"\nEngine exit code: {report['exit']}"
        report["error"] = detail
        if isinstance(exc, ParityError):
            report["parity_failure"] = exc.diagnostic
            exc.args = (detail,)
            raise
        if detail == str(exc):
            raise
        raise ValueError(detail) from exc
    finally:
        (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if load_only:
        print(f"{pack} loaded and shut down successfully")
    else:
        requests = report["requests"]
        tokens = sum(row["count"] for row in requests)
        print(f"{pack} parity passed for {len(requests)} requests and {tokens} token IDs")
    return 0
