"""Score V01 development windows with the paired GGUF reader. No holdout mode."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from .data import DOMAINS, RULE, TOKENIZER
from .manifest import digest, file_digest, write_once
from .replay import ROOT, ROWS, execution, reader_identity, vocabulary
from .score import DocumentScores

ARMS = (("bf16", "bf16", 34), ("bf16_repeat", "bf16", 34),
        ("a0", "a0", 37), ("a0_repeat", "a0", 37), ("common", "a0", 34))
PAIRS = (("bf16", "a0"), ("bf16", "bf16_repeat"), ("a0", "a0_repeat"),
         ("bf16", "common"), ("a0", "common"))


def _load_view(path):
    from .development import load_view
    return load_view(path)


def _select(view, diagnostic):
    if set(view) != {"dev", "fit", "hashes"}:
        raise ValueError("expected only the developer view")
    dev = view["dev"]
    if len(dev) != 256 or digest(dev) != view["hashes"]["dev"]:
        raise ValueError("invalid development split")
    if len({r["id"] for r in dev}) != len(dev):
        raise ValueError("duplicate document")
    for i, row in enumerate(dev):
        ids = row["tokens"]
        if (row["domain"] != DOMAINS[i % 4] or row["tokenizer_revision"] != TOKENIZER
                or row["sampling"] != RULE or len(ids) != 256
                or any(type(x) is not int or not 0 <= x < 151936 for x in ids)
                or digest(ids) != row["tokens_sha256"]):
            raise ValueError("invalid development window")
    return dev[:4] if diagnostic else dev


@dataclass(frozen=True)
class Reader:
    files: dict
    hashes: dict
    device: str
    identity: str
    size: int
    vocab_sha: str
    details: dict

    def verify(self):
        for key, path in self.files.items():
            _verify(path, self.hashes[key])


def _verify(path, expected):
    if file_digest(path) != expected:
        raise ValueError(f"changed file: {path.name}")


def _vocabulary(path):
    from qwen3_trellis import gguf
    return vocabulary(gguf.GGUFReader(path).fields)


def _reader(build, gpu, *, include_a0=True):
    sys.path.insert(0, str(ROOT / "tools"))
    from qwen3_trellis import LLAMA_BUILD
    from quant_amd.device import certify_device

    pin = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
    vocab_sha = json.loads((ROOT / "experiments/fisher/pilot-window.json").read_bytes())["vocab_sha256"]
    files = dict(bf16=build/"Qwen3-8B-BF16.gguf",
                 reader=LLAMA_BUILD/"bin/qwen3_logits.exe", tokenizer=build/"Qwen3-8B/tokenizer.json",
                 source_lock=ROOT/"deps/sources.lock.json")
    models = {"bf16": pin["bf16_sha256"]}
    if include_a0:
        files["a0"] = build/"Qwen3-8B-FisherPilot.gguf"
        models["a0"] = pin["control_sha256"]
    for name in ("ggml.dll", "llama.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll"):
        files[name] = files["reader"].parent / name
    hashes = {k: file_digest(p) for k, p in files.items()}
    for key, expected in {**models, "tokenizer": TOKENIZER}.items():
        if hashes[key] != expected:
            raise ValueError(f"untrusted {key}")
    for key in models:
        if _vocabulary(files[key]) != (151936, vocab_sha):
            raise ValueError("untrusted vocabulary")
    adapter = certify_device(gpu)
    details = dict(adapter=asdict(adapter),
                   environment={k: v for k, v in os.environ.items() if k.startswith("GGML_VK_")})
    return Reader(files, hashes, adapter.reader_name, reader_identity(adapter.reader_ids, adapter.vulkan),
                  151936, vocab_sha, details)


def _configs(log, reader, layers, n):
    sections = re.split(r"^qwen3_window index=(\d+)$", log, flags=re.M)
    if (sections[1::2] != list(map(str, range(n))) or log.count("qwen3_window") != n
            or log.count("qwen3_logits ") != n or "qwen3_matmul " in sections[0]):
        raise ValueError("missing or reordered window trace")
    if log.count("qwen3_digest") != n:
        raise ValueError("missing or duplicate window digest")
    configs = []
    for i, block in enumerate(sections[2::2]):
        stamp = re.search(rf"^qwen3_digest index={i} ids_sha256=([0-9a-f]{{64}}) "
                          r"logits_sha256=([0-9a-f]{64})$", block, re.M)
        if not stamp or stamp.start() < block.rfind("qwen3_matmul "):
            raise ValueError("invalid or misplaced window digest")
        config = execution(sections[0] + block, layers, reader.device, reader.identity,
                           reader.size, text_verified=0)
        configs.append(dict(config, index=i, ids_sha256=stamp[1], logits_sha256=stamp[2]))
    return configs


def _matrix(stream, size):
    return np.fromfile(stream, dtype="<f4", count=len(ROWS)*size).reshape(len(ROWS), size)


def _produce(folder, scratch, reader, arm, rows, ids, runtime_hash):
    name, model, layers = arm
    output = scratch / f"{name}.bin"
    log = folder / f"{name}.log"
    ids_hash = sha256(ids).hexdigest()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    print(folder.name, name, layers, len(rows), flush=True)
    with tempfile.NamedTemporaryFile(delete_on_close=False) as tokens, log.open("xb") as stream:
        tokens.write(ids.tobytes())
        tokens.close()
        inputs = Path(tokens.name)
        _verify(inputs, ids_hash)
        subprocess.run([reader.files["reader"], reader.files[model], str(layers), reader.device,
                        reader.identity, inputs, output, "--batch", str(len(rows))],
                       check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=300*len(rows))
        if not output.is_file() or output.is_symlink():
            raise ValueError("invalid reader output")
        _verify(inputs, ids_hash)
    if output.stat().st_size != len(rows) * len(ROWS) * reader.size * 4:
        raise ValueError("incorrect batch length")
    configs = _configs(log.read_text(encoding="utf-8", errors="replace"), reader, layers, len(rows))
    records = []
    with output.open("rb") as stream:
        for i, row in enumerate(rows):
            ids_sha = sha256(ids[i]).hexdigest()
            logits_sha = sha256(_matrix(stream, reader.size)).hexdigest()
            if configs[i]["ids_sha256"] != ids_sha or configs[i]["logits_sha256"] != logits_sha:
                raise ValueError(f"window digest mismatch at index {i}")
            records.append(dict(doc_id=row["id"], rows=ROWS, ids_sha256=ids_sha,
                                vocab_size=reader.size, vocab_sha256=reader.vocab_sha,
                                model_sha256=reader.hashes[model], config=configs[i],
                                logits_sha256=logits_sha))
    return write_once(folder / f"{name}.json",
                      dict(runtime_sha256=runtime_hash, log_sha256=file_digest(log),
                           ids_sha256=ids_hash, records=records))


def _manifest(folder, name, expected, runtime_hash, ids):
    path = folder / f"{name}.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("changed batch manifest")
    manifest = json.loads(raw)
    if manifest["runtime_sha256"] != runtime_hash or manifest["ids_sha256"] != sha256(ids).hexdigest():
        raise ValueError("batch provenance mismatch")
    _verify(folder / f"{name}.log", manifest["log_sha256"])
    return manifest["records"]


def _pair(folder, scratch, reader, pair, book, rows, ids, runtime_hash, manifests):
    left, right = pair
    _verify(folder.parent / "runtime.json", runtime_hash)
    a, b = (_manifest(folder, k, manifests[k], runtime_hash, ids) for k in pair)
    mask = np.zeros(256, bool)
    mask[ROWS] = True
    result = []
    with (scratch / f"{left}.bin").open("rb") as teacher, (scratch / f"{right}.bin").open("rb") as candidate:
        for i, row in enumerate(rows):
            p, q = _matrix(teacher, reader.size), _matrix(candidate, reader.size)
            record = book.add(row["id"], p, q, ids[i], mask, a[i], b[i])
            delta = max(float(np.max(np.abs(np.subtract(p[j], q[j], dtype=np.float64))))
                        for j in range(len(ROWS)))
            result.append(dict(record, domain=row["domain"], max_logit_delta=delta))
        if teacher.read(1) or candidate.read(1):
            raise ValueError("trailing logits")
    return result


def _prepare(view, out, diagnostic, batch):
    if type(batch) is not int or not 4 <= batch <= 16:
        raise ValueError("batch must be 4..16")
    data = _load_view(view)
    selected = _select(data, diagnostic)
    out.mkdir(parents=True, exist_ok=False)
    return data, selected


def run(view, out, *, diagnostic=False, batch=16, build=ROOT/"build", gpu="auto"):
    data, selected = _prepare(view, out, diagnostic, batch)
    reader = _reader(build, gpu)
    pairs = PAIRS if diagnostic else PAIRS[:1]
    arms = [arm for arm in ARMS if any(arm[0] in pair for pair in pairs)]
    return _measure(out, data, selected, reader, diagnostic, batch, arms, pairs)


def _measure(out, data, selected, reader, diagnostic, batch, arms, pairs, *, study=None):
    runtime = dict(split="dev", diagnostic=diagnostic, view_sha256=digest(data), batch=batch,
                   input_hashes=reader.hashes, details=reader.details, vocab_sha256=reader.vocab_sha,
                   device=reader.device, identity=reader.identity, rows=ROWS)
    if study is not None:
        runtime["study"] = study
    runtime_hash = write_once(out/"runtime.json", runtime)
    books = {"_to_".join(pair): DocumentScores() for pair in pairs}
    maxima = dict.fromkeys(books, 0.)
    chunks = []
    for start in range(0, len(selected), batch):
        rows = selected[start:start+batch]
        ids = np.asarray([row["tokens"] for row in rows], dtype="<i4")
        folder = out / f"{start:04d}"
        folder.mkdir()
        if shutil.disk_usage(folder).free < len(rows)*len(arms)*len(ROWS)*reader.size*4 + 128*2**20:
            raise OSError("insufficient free space for batch")
        with tempfile.TemporaryDirectory(dir=folder, prefix="logits-") as temp:
            scratch = Path(temp)
            manifests = {arm[0]: _produce(folder, scratch, reader, arm, rows, ids, runtime_hash)
                         for arm in arms}
            records = {}
            for pair in pairs:
                key = "_to_".join(pair)
                records[key] = _pair(folder, scratch, reader, pair, books[key], rows, ids, runtime_hash, manifests)
                maxima[key] = max(maxima[key], *(r["max_logit_delta"] for r in records[key]))
            chunks.append(dict(folder=folder.name, manifests=manifests,
                               records_sha256=write_once(folder/"records.json", records)))
    reader.verify()
    _verify(out/"runtime.json", runtime_hash)
    for chunk in chunks:
        folder = out / chunk["folder"]
        _verify(folder/"records.json", chunk["records_sha256"])
        for name, expected in chunk["manifests"].items():
            path = folder / f"{name}.json"
            _verify(path, expected)
            _verify(folder / f"{name}.log", json.loads(path.read_bytes())["log_sha256"])
    result = dict(runtime_sha256=runtime_hash, chunks=chunks,
                  pairs={k: dict(v.metrics(), max_logit_delta=maxima[k]) for k, v in books.items()})
    if study is not None:
        result["study"] = study
    write_once(out/"scores.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--diagnostic", action="store_true", help="First dev window per domain and repeats")
    parser.add_argument("--build", type=Path, default=ROOT/"build")
    parser.add_argument("--gpu", default="auto")
    print(json.dumps(run(**vars(parser.parse_args()))["pairs"], allow_nan=False))
