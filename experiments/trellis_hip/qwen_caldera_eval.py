"""Run one full Qwen4 pack at a time with the Caldera fork's text protocol."""
import argparse
from functools import cache
import runpy
from contextlib import contextmanager
import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter

import numpy as np

from qwen_bf16_encode import ROOT, digest

from serve_qwen_h64 import CONTROL, DIGESTS, FREQUENCY, MODEL, SDK_DLLS, evaluation_environment, verify_digest

WORK = Path(os.environ.get("H64_WORK", ROOT/"build/qwen4-bf16-full")).resolve()
FORK = Path(os.environ.get("H64_CALDERA", ROOT/"build/caldera-fork")).resolve()
ENGINE = FORK/"bin/basalt.exe"


def _uniform_pack(work):
    """Keep the old default when present; accept the renamed identical pack."""
    legacy = work/"Qwen4-35B-A3B-Trellis-H64.basalt"
    renamed = work/"Qwen4-35B-A3B-Pumita-2.25bpw.basalt"
    return renamed if not legacy.is_file() and renamed.is_file() else legacy


MODELS = {"h64": _uniform_pack(WORK),
          "stq": Path(os.environ.get("H64_STQ_PACK",
                      ROOT/"build/Qwen4-Caldera-STQ3/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt")).resolve()}
EVAL = "46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
WINDOW_BYTES = 127*(12+4*248320)
# Archived 6.4 control, first four development windows, all FP32 log probabilities.
HISTORICAL_ROWS = "6e6f16f842b9e6ae684bbb7910899b0526b5d360747c962e6f7ca9ecb888ba48"
# Independent HIP 6.4 run with the control profile, context 512, no EOS override.
EXTENDED_ROWS = "c5c123d2a153ed2352119acea78ebaaf6db8ece9d315ca2f3c4916b407c1de43"


def generation_tokenizer():
    """Only free generation needs the optional tokenizer package and BF16 tree."""
    root = Path(os.environ.get("H64_BF16_ROOT", ROOT/"build/Qwen4-35B-A3B-BF16"))
    path = root/"tokenizer-compat/tokenizer.json"
    verify_digest(path, TOKENIZER_SHA256)
    from tokenizers import Tokenizer, __version__
    return Tokenizer.from_file(str(path)), dict(sha256=TOKENIZER_SHA256, version=__version__)


@cache
def monitor_types():
    # Resolve the optional Windows probe relative to this checkout even with -E.
    probe = runpy.run_path(str(ROOT / "tools/bench_package.py"))
    return probe["GpuCounters"], probe["ProcessMemory"]


def measure(process, stop, peaks):
    GpuCounters, ProcessMemory = monitor_types()
    gpu = GpuCounters()
    api = ct.WinDLL("psapi")
    try:
        while not stop.is_set():
            m = ProcessMemory()
            if api.GetProcessMemoryInfo(ct.c_void_p(int(process._handle)), ct.byref(m), ct.sizeof(m)):
                peaks["working_set_bytes"] = max(m.peak_ws, peaks.get("working_set_bytes", 0))
                peaks["peak_commit_bytes"] = max(m.peak_commit, peaks.get("peak_commit_bytes", 0))
            for key, value in gpu.sample(process.pid).items():
                if value is not None:
                    peaks[key] = max(peaks.get(key, 0), value)
            stop.wait(0.1)
    finally:
        peaks["counter_errors"] = sorted(gpu.errors)
        gpu.close()


@contextmanager
def deadline(process, seconds, phase):
    """Kill only our child to unblock stalled protocol pipe operations."""
    expired = threading.Event()

    def expire():
        expired.set()
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    except BaseException as exc:
        if expired.is_set():
            raise TimeoutError(f"Caldera {phase} timed out after {seconds:g}s") from exc
        raise
    finally:
        timer.cancel()
        timer.join()
    if expired.is_set():
        raise TimeoutError(f"Caldera {phase} timed out after {seconds:g}s")


def receive(process, end):
    emitted = []
    for line in process.stdout:
        words = line.split()
        if not words:
            continue
        if words[0] == "ERR":
            raise RuntimeError(line.strip())
        if words[0] == "T":
            emitted.append(int(words[1]))
        if words[0] == end:
            return words, emitted
    raise RuntimeError(f"Caldera exited before {end}, see engine log")


def request(process, command, ids):
    start = perf_counter()
    process.stdin.write(command + " " + ",".join(map(str, ids)) + "\n")
    process.stdin.flush()
    w, tokens = receive(process, "DONE")
    return dict(wall_s=perf_counter()-start, generated=int(w[1]), prompt=int(w[2]),
                prefill_ms=float(w[3]), decode_ms=float(w[4]), finish=w[5],
                reused=int(w[8]), tokens=tokens, protocol=w)


def check_scores(reply, *, hybrid=False):
    done = reply["protocol"]
    if (len(done) != 17 or done[:3] != ["DONE", "127", "129"] or done[5:9] != ["length", "0", "0", "0"]
            or done[14:] != ["129", "0", "127"]
            or reply["prompt"] != 129 or reply["generated"] != 127 or reply["finish"] != "length"
            or reply["reused"] or len(reply["tokens"]) != 127 or not any(reply["tokens"])
            or not all(0 <= token < 248320 for token in reply["tokens"])):
        raise ValueError(f"Unexpected forced score response: {reply['protocol']}")
    if not all(math.isfinite(float(value)) and float(value) > 0 for value in done[3:5]):
        raise ValueError(f"Unexpected score timings: {done}")
    if hybrid:
        hits, lookups = map(int, done[9:11])
        if (not 0 <= hits < lookups == 40 * 8 * 127
                or int(done[12]) != 0 or float(done[13]) != 0):
            raise ValueError(f"Unexpected hybrid traffic: {done}")


def run(model, folder, start, count, generate, *, profile=None, monitor=True, engine=None, slots=None,
        max_context=512, historical_parity=False, timeout_s=600, mixed_pack=None, mixed_sha256=None):
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not 0 < timeout_s <= threading.TIMEOUT_MAX):
        raise ValueError(f"Choose a positive --timeout-s up to {threading.TIMEOUT_MAX:g}")
    extended = (start, count, max_context) == (64, 64, 512)
    if historical_parity and (model != "h64" or slots is not None or not profile or generate
                              or not (extended or (start, count, max_context) == (0, 4, 1024))):
        raise ValueError("Historical parity requires H64 with a profile, windows 0-3 at context 1024 "
                         "or control windows 64-127 at context 512")
    if type(max_context) is not int or max_context not in (512, 1024):
        raise ValueError("Choose --max-context 512 or 1024")
    if engine is not None and slots is None:
        raise ValueError("--engine requires --slots")
    engine = engine or ENGINE
    decoder, config, placement = None, None, []
    if slots is not None:
        from qwen_h64_hybrid import placement_flags
        if model != "h64" or not profile:
            raise ValueError("Hybrid scoring needs H64 and a frequency profile")
        if type(slots) is not int:
            raise ValueError("Choose an integer partial expert cache")
        placement = placement_flags(slots)
        verify_digest(profile, DIGESTS[FREQUENCY])
        config = json.loads((engine.parent/"h64-config.json").read_bytes())
        if not isinstance(config, dict) or type(config.get("cpu_avx2")) is not bool:
            raise ValueError("Expected a boolean cpu_avx2 build receipt")
        verify_digest(engine, config.get("engine_sha256"))
        decoder = "AVX2" if config["cpu_avx2"] else "portable"
    env = evaluation_environment(engine)
    path = WORK/"corpus/eval.i32"
    if not 0 <= start < start+count <= 2048 or count > 64:
        raise ValueError("Invalid evaluation range")
    if digest(path) != EVAL:
        raise ValueError("Check evaluation inputs")
    data = np.fromfile(path, dtype="<i4").reshape(2048, 256)
    if monitor:
        # Windows counters are optional. Fail before launch if the tool is missing.
        monitor_types()
    if folder.exists():
        raise FileExistsError(folder)
    rows = folder/"rows.bin"
    if model == "mixed":
        if not mixed_pack or not mixed_sha256:
            raise ValueError("Mixed scoring needs a pack and expected SHA-256")
        pack = Path(mixed_pack).resolve()
    else:
        if mixed_pack is not None or mixed_sha256 is not None:
            raise ValueError("Mixed arguments require --model mixed")
        pack = MODELS[model]
    args = [str(engine), "--serve", "--model", str(pack), "--gpu", "0",
            "--max-context", str(max_context), "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--ppl-out", str(rows)]
    if profile:
        args += ["--expert-profile", str(profile)]
    if historical_parity and not extended:
        args += ["--eos-ids", "248319"]
    args += placement
    report = dict(passed=False, model=model, bytes=pack.stat().st_size, engine_sha256=digest(engine),
                  model_sha256=digest(pack), profile_sha256=digest(profile) if profile else None,
                  argv=args, sdk=SDK_DLLS, visible=env["HIP_VISIBLE_DEVICES"],
                  eval_sha256=EVAL, start=start, count=count, timeout_s=timeout_s, generation=[], scores=[], peaks={})
    if model == "mixed" and report["model_sha256"] != mixed_sha256:
        raise ValueError("Incorrect mixed pack SHA-256")
    if historical_parity:
        if (report["model_sha256"] != DIGESTS[MODEL] or
                report["profile_sha256"] not in (DIGESTS[CONTROL], DIGESTS[FREQUENCY])):
            raise ValueError("Unexpected historical model or profile")
        if extended and report["profile_sha256"] != DIGESTS[CONTROL]:
            raise ValueError("Extended historical parity requires the control profile")
        report["reference_rows_sha256"] = EXTENDED_ROWS if extended else HISTORICAL_ROWS
    if decoder:
        if report["model_sha256"] != DIGESTS[MODEL]:
            raise ValueError("Wrong official H64 pack")
        report.update(decoder=decoder, slots=slots, config=config, done=[])
    if generate:
        tok, report["tokenizer"] = generation_tokenizer()
    folder.mkdir(parents=True, exist_ok=False)
    try:
        with (folder/"engine.log").open("xb") as log:
            begin = perf_counter()
            proc = subprocess.Popen(args, cwd=engine.parent if decoder else FORK, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=log, text=True, encoding="utf-8", errors="replace", bufsize=1)
            stop = threading.Event()
            meter = threading.Thread(target=measure, args=(proc, stop, report["peaks"]), daemon=True)
            try:
                if monitor:
                    meter.start()
                report["phase"] = "READY"
                with deadline(proc, timeout_s, "READY"):
                    ready, _ = receive(proc, "READY")
                if ready != ["READY", str(max_context), "stop"]:
                    raise ValueError(f"Unexpected server context: {ready}")
                report["load_s"] = perf_counter()-begin
                print(model, "ready", report["load_s"], flush=True)
                if generate:
                    for i in [0, 1, 2, 3]:
                        report["phase"] = f"GEN generation window {i}"
                        with deadline(proc, timeout_s, report["phase"]):
                            reply = request(proc, "GEN 64 temperature=0", data[i, :128])
                        if (not any(reply["tokens"]) or reply["prompt"] != 128 or reply["reused"]
                                or reply["generated"] != len(reply["tokens"]) or reply["generated"] > 64
                                or not all(0 <= token < 248320 for token in reply["tokens"])):
                            raise ValueError(f"Unexpected generation: {reply}")
                        reply.update(window=i, continuation=tok.decode(reply["tokens"]))
                        report["generation"].append(reply)
                        print(model, i, reply["protocol"], flush=True)
                for i, ids in enumerate(data[start:start+count]):
                    report["phase"] = f"GEN score window {start+i}"
                    with deadline(proc, timeout_s, report["phase"]):
                        reply = request(proc, "GEN 1 score=128 score_top=0 ppl_t=16", ids)
                    check_scores(reply, hybrid=decoder is not None)
                    if decoder:
                        report["done"].append(reply["protocol"])
                    if rows.stat().st_size != (i+1)*WINDOW_BYTES:
                        raise ValueError(f"Unexpected score length: {rows.stat().st_size}")
                    report["scores"].append(reply["wall_s"])
                    print(model, start+i, "score", reply["wall_s"], flush=True)
                if proc.poll() is None:
                    report["phase"] = "QUIT"
                    with deadline(proc, timeout_s, "QUIT"):
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                        proc.wait()
            finally:
                failure = sys.exception()
                stop.set()
                try:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
                except Exception as exc:
                    if failure is None:
                        raise
                    report.setdefault("cleanup_errors", []).append(f"{type(exc).__name__}: {exc}")
                finally:
                    report["exit"] = proc.returncode
                    if meter.ident is not None:
                        meter.join(timeout=10)
                    # Do not let a broken stdin pipe replace the original timeout/ERR.
                    for stream in (proc.stdin, proc.stdout):
                        try:
                            getattr(stream, "close", lambda: None)()
                        except Exception as exc:
                            if failure is None:
                                raise
                            report.setdefault("cleanup_errors", []).append(f"{type(exc).__name__}: {exc}")
        if proc.returncode:
            raise RuntimeError(f"Engine exit {proc.returncode}")
        report["phase"] = "validation"
        text = (folder/"engine.log").read_text(errors="replace")
        if decoder:
            dispatch = [line.strip() for line in text.splitlines() if "H64 row decoder:" in line]
            if (dispatch != [f"basalt cpu: H64 row decoder: {decoder}"]
                    or not all(s in text for s in ("resident RAM mode:", "adaptive swaps off",
                                                  f"pre-filled {slots} of {slots} slots from the profile",
                                                  f"token graph hit path: {slots} resident experts,",
                                                  "(page-locked)"))):
                raise ValueError("Missing hybrid dispatch or residency evidence")
        if profile and f"{profile.name}: 10240 ranked pairs" not in text:
            raise ValueError("Selected expert profile missing from Caldera log")
        if "9070 XT" not in text or "/ runtime 70253.21" not in text:
            raise ValueError("Expected RX 9070 XT and HIP 7.2.1 in the Caldera log")
        report["rows_sha256"] = digest(rows)
        if historical_parity:
            if ("pre-filled 10240 of 10240 slots" not in text or
                    "token graph hit path: 10240 resident experts," not in text):
                raise ValueError("Historical comparison requires full GPU residency")
            if report["rows_sha256"] != report["reference_rows_sha256"]:
                report["error"] = "Historical score mismatch"
                raise ValueError(report["error"])
        report["phase"] = "complete"
        report["passed"] = True
        return report
    except BaseException as exc:
        report["passed"] = False
        report["error"] = str(exc)
        report["error_type"] = type(exc).__name__
        raise
    finally:
        # Readers must never see a partially serialized receipt or premature success.
        pending = folder/"run.json.tmp"
        failure = sys.exception()
        try:
            pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(folder/"run.json")
        except Exception as exc:
            if failure is None:
                raise
            failure.add_note(f"Could not persist Caldera failure: {exc}")


if __name__ == "__main__":
    import msvcrt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=(*MODELS, "mixed"), required=True)
    p.add_argument("--mixed-pack", type=Path)
    p.add_argument("--mixed-sha256")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--max-context", type=int, choices=(512, 1024), default=512)
    p.add_argument("--profile", type=Path)
    p.add_argument("--engine", type=Path, help="Override the executable for staged hybrid checks")
    p.add_argument("--slots", type=int, help="Use a fixed partial H64 expert cache")
    p.add_argument("--timeout-s", type=float, default=600, help="Deadline in seconds for READY, each GEN, and QUIT")
    p.add_argument("--monitor", action="store_true", help="Collect optional Windows counters from tools")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--historical-parity", action="store_true",
                   help="Require exact HIP 6.4 scores on windows 0-3 (context 1024) or 64-127 (control, context 512)")
    a = p.parse_args()
    if not (0 <= a.start and 1 <= a.count <= 64 and a.start+a.count <= 2048):
        p.error("Invalid evaluation range")
    if a.engine and a.slots is None:
        p.error("--engine requires --slots")
    with (WORK/"gpu.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(a.model, a.out.resolve(), a.start, a.count, a.generate,
            profile=a.profile.resolve() if a.profile else None, monitor=a.monitor,
            engine=a.engine.resolve() if a.engine else None, slots=a.slots, max_context=a.max_context,
            historical_parity=a.historical_parity, timeout_s=a.timeout_s,
            mixed_pack=a.mixed_pack, mixed_sha256=a.mixed_sha256)
