"""Run one full Qwen4 pack at a time with the Caldera fork's text protocol."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import threading
from time import perf_counter

import numpy as np

from qwen_bf16_encode import ROOT, digest

WORK = ROOT/"build/qwen4-bf16-full"
FORK = ROOT/"build/caldera-fork"
ENGINE = FORK/"bin/basalt.exe"
MODELS = {"h64": WORK/"Qwen4-35B-A3B-Trellis-H64.basalt",
          "stq": ROOT/"build/Qwen4-Caldera-STQ3/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt"}
EVAL = "46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84"
WINDOW_BYTES = 127*(12+4*248320)


def measure(process, stop, peaks):
    from bench_package import GpuCounters, ProcessMemory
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


def run(model, folder, start, count, generate):
    from tokenizers import Tokenizer
    path = WORK/"corpus/eval.i32"
    if digest(path) != EVAL or os.environ.get("HIP_VISIBLE_DEVICES") != "1":
        raise ValueError("Check evaluation inputs and the HIP 6.4 adapter index")
    data = np.fromfile(path, dtype="<i4").reshape(2048, 256)
    folder.mkdir(parents=True, exist_ok=False)
    rows = folder/"rows.bin"
    pack = MODELS[model]
    args = [str(ENGINE), "--serve", "--model", str(pack), "--gpu", "0",
            "--max-context", "512", "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--ppl-out", str(rows)]
    report = dict(model=model, bytes=pack.stat().st_size, engine_sha256=digest(ENGINE),
                  eval_sha256=EVAL, start=start, count=count, generation=[], scores=[], peaks={})
    with (folder/"engine.log").open("xb") as log:
        begin = perf_counter()
        proc = subprocess.Popen(args, cwd=FORK, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, text=True, encoding="utf-8", errors="replace", bufsize=1)
        stop = threading.Event()
        meter = threading.Thread(target=measure, args=(proc, stop, report["peaks"]), daemon=True)
        meter.start()
        try:
            receive(proc, "READY")
            report["load_s"] = perf_counter()-begin
            print(model, "ready", report["load_s"], flush=True)
            if generate:
                tok = Tokenizer.from_file(str(ROOT/"build/Qwen4-35B-A3B-BF16/tokenizer-compat/tokenizer.json"))
                for i in [0, 1, 2, 3]:
                    reply = request(proc, "GEN 64 temperature=0", data[i, :128])
                    if not reply["tokens"] or reply["prompt"] != 128 or reply["reused"]:
                        raise ValueError(f"Unexpected generation: {reply}")
                    reply.update(window=i, continuation=tok.decode(reply["tokens"]))
                    report["generation"].append(reply)
                    print(model, i, reply["protocol"], flush=True)
            for i, ids in enumerate(data[start:start+count]):
                reply = request(proc, "GEN 1 score=128 score_top=0 ppl_t=16", ids)
                if rows.stat().st_size != (i+1)*WINDOW_BYTES:
                    raise ValueError(f"Unexpected score length: {rows.stat().st_size}")
                report["scores"].append(reply["wall_s"])
                print(model, start+i, "score", reply["wall_s"], flush=True)
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=60)
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
            stop.set()
            meter.join()
            (folder/"run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Engine exit {proc.returncode}")
    return report


if __name__ == "__main__":
    import msvcrt
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--generate", action="store_true")
    a = p.parse_args()
    if not (0 <= a.start and 1 <= a.count <= 64 and a.start+a.count <= 2048):
        p.error("Invalid evaluation range")
    with (WORK/"gpu.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(a.model, a.out.resolve(), a.start, a.count, a.generate)
