"""Verify independent device copies and schedule setup without executing LDLQ."""
import argparse
import ctypes as ct
import json
from pathlib import Path

from ember_multi import load
from hip_encoder import check
from hip_resident import resident
from hashlib import sha256
from qwen3_trellis import levels
from search_tune import CONFIGS, KEYS, runtime_path, validate_equal


def run(dll, report, runtime):
    path = runtime_path(runtime)
    hip = ct.CDLL(str(path.resolve()))
    lib_digest = sha256(dll.read_bytes()).hexdigest()
    digest = sha256(path.read_bytes()).hexdigest()
    runs = [r for r in report["runs"] if r["runtime"] == runtime]
    if len(runs) != 2:
        raise ValueError("Incomplete runtime pair")
    for entry in runs:
        validate_equal((digest, lib_digest, sha256(levels()).hexdigest()),
                       (entry["runtime_sha256"], entry["dll"], entry["table"]))
    rows = []
    for layer in (1, 2, 3):
        for key in KEYS:
            raw, counts, weights = load(layer, key)
            for entry in runs:
                case = entry["cases"][f"{layer}-{key}"]
                validate_equal((case["shape"], case["weights"]),
                               (list(weights.shape), sha256(weights).hexdigest()))
            with resident(dll, raw, counts, weights, levels()) as bank:
                fn = bank.lib.search_check_bank
                fn.argtypes, fn.restype = [ct.c_void_p], ct.c_char_p
                check(fn(bank.handle))
                selected = report["summary"][runtime][key]["selected"]
                configs = list(CONFIGS) if layer == 1 else [selected]
                for cfg in configs:
                    with bank.schedule(32, search=cfg):
                        pass
                with bank.schedule(32):
                    pass
                try:
                    with bank.schedule(32, search="lds-257"):
                        raise AssertionError("Invalid launch accepted")
                except ValueError as exc:
                    if str(exc) != "Invalid search configuration":
                        raise
                rows.append(dict(layer=layer, key=key, bytes=raw.nbytes+weights.nbytes,
                                 selected=selected, schedules_created=configs))
    return dict(runtime=runtime, dll=lib_digest, runtime_sha256=digest, copies=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--runtime", choices=("sdk", "system"), required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.dll, json.loads(args.report.read_bytes()), args.runtime), indent=2))
