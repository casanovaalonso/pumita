"""P04 development smoke test against the pinned V02 BF16 reader.

The zero-layer probe checks all 253 matrix products per window. It still
requires the Vulkan-capable reader and cannot establish CPU-only deployment.
"""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import windows as w
from evaluation.manifest import digest, write_once
from evaluation.paired_windows import _hold_candidates
from evaluation.score import DocumentScores

if __package__:
    from . import base_package
else:
    import base_package


_THRESHOLD = "GGML_OP_OFFLOAD_MIN_BATCH"
_HOST_THRESHOLD = "2147483647"


@contextmanager
def _host_threshold():
    # The pinned fork can promote host weights to Vulkan at a batch of 32.
    # Change only the zero-layer reader invocation in this single-process CLI.
    previous = os.environ.get(_THRESHOLD)
    os.environ[_THRESHOLD] = _HOST_THRESHOLD
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_THRESHOLD]
        else:
            os.environ[_THRESHOLD] = previous


def _measure(out, data, rows, reader, report, vulkan_only):
    arms = [("bf16", "bf16", 34), ("base", "base", 37)]
    pairs = [("bf16", "base")]
    if not vulkan_only:
        arms.append(("base_ngl0", "base", 0))
        pairs.extend([("bf16", "base_ngl0"), ("base", "base_ngl0")])
    study = dict(split="dev", confirmatory=False, documents=len(rows), report=report,
                 layers={name: layers for name, _, layers in arms}, cpu_without_vulkan=False,
                 offload_threshold=os.environ.get(_THRESHOLD),
                 ngl0_offload_threshold=None if vulkan_only else _HOST_THRESHOLD)
    runtime = dict(split="dev", diagnostic=True, batch=4, view_sha256=digest(data),
                   input_hashes=reader.hashes, details=reader.details, vocab_sha256=reader.vocab_sha,
                   device=reader.device, identity=reader.identity, rows=w.ROWS, study=study)
    runtime_hash = write_once(out/"runtime.json", runtime)
    folder = out/"0000"
    folder.mkdir()
    ids = np.asarray([row["tokens"] for row in rows], dtype="<i4")
    if shutil.disk_usage(folder).free < len(rows)*len(arms)*len(w.ROWS)*reader.size*4 + 128*2**20:
        raise OSError("insufficient free space for smoke test")
    manifests, metrics, records = {}, {}, {}
    host_gpu_products = None
    with tempfile.TemporaryDirectory(dir=folder, prefix="logits-") as tmp:
        scratch = Path(tmp)
        for arm in arms:
            name, _, layers = arm
            with _host_threshold() if layers == 0 else nullcontext():
                manifests[name] = w._produce(folder, scratch, reader, arm, rows, ids, runtime_hash)
            if layers == 0:
                host = w._manifest(folder, name, manifests[name], runtime_hash, ids)
                host_gpu_products = [row["config"]["gpu_products"] for row in host]
                if host_gpu_products != [0]*len(rows):
                    raise ValueError("ngl=0 still executed matrix products on Vulkan")
        for pair in pairs:
            key = "_to_".join(pair)
            book = DocumentScores()
            records[key] = w._pair(folder, scratch, reader, pair, book, rows, ids, runtime_hash, manifests)
            metrics[key] = dict(book.metrics(), max_logit_delta=max(r["max_logit_delta"] for r in records[key]))

    record_hash = write_once(folder/"records.json", records)
    reader.verify()
    w._verify(out/"runtime.json", runtime_hash)
    w._verify(folder/"records.json", record_hash)
    for name, pin in manifests.items():
        w._manifest(folder, name, pin, runtime_hash, ids)
    result = dict(runtime_sha256=runtime_hash, study=dict(study, ngl0_gpu_products=host_gpu_products),
                  chunks=[dict(folder=folder.name, manifests=manifests, records_sha256=record_hash)],
                  pairs=metrics)
    write_once(out/"scores.json", result)
    return result


def run(package, report_sha256, view, out, *, build=w.ROOT/"build", vulkan_only=False):
    if type(vulkan_only) is not bool:
        raise ValueError("expected boolean vulkan_only")
    with (base_package.open_package(package, report_sha256) as (model, report),
          _hold_candidates({"bf16": build/"Qwen3-8B-BF16.gguf"}) as pinned):
        data, rows = w._prepare(view, out, True, 4)
        reader = w._reader(build, "uuid:" + report["gpu_uuid"], include_a0=False)
        if (reader.hashes["bf16"] != report["input_sha256"]
                or reader.files["bf16"].resolve(strict=True) != pinned["bf16"]
                or reader.details["adapter"]["vulkan"]["uuid"].lower() != report["gpu_uuid"]):
            raise ValueError("reader and conversion identities differ")
        if w._vocabulary(model) != (reader.size, reader.vocab_sha):
            raise ValueError("untrusted base vocabulary")
        files = reader.files | pinned | {"base": model, "report": model.parent/"report.json"}
        hashes = reader.hashes | {"base": report["model_sha256"], "report": report_sha256}
        reader = replace(reader, files=files, hashes=hashes)
        return _measure(out, data, rows, reader, report, vulkan_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True, help="External SHA-256 of report.json")
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=w.ROOT/"build")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vulkan-only", action="store_true", help="Omit the separate zero-layer probe")
    results = run(**vars(parser.parse_args()))
    print(json.dumps(results["pairs"], allow_nan=False, indent=2))
