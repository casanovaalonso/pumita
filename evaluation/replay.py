"""V02 development-only replay of one historical window. Never opens confirmation data."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from .data import TOKENIZER
from .manifest import digest, file_digest, write_once
from .score import DocumentScores

ROOT = Path(__file__).resolve().parents[1]
PILOT_TEXT = "0b12bee55543ea436e7a6538bb36d1b22a3eb143d469694e04e5f8f98158de7a"
DOC = "pilot-english-window-0"
ROWS = list(range(128, 255))


def read_logits(path, size):
    if path.stat().st_size != len(ROWS) * size * 4:
        raise ValueError(f"unexpected logit length: {path.name}")
    return np.memmap(path, mode="r", dtype="<f4", shape=(len(ROWS), size))


def vocabulary(fields):
    values = {k: v.contents() for k, v in fields.items() if k.startswith("tokenizer.ggml.")}
    return len(values["tokenizer.ggml.tokens"]), digest(values)


def reader_identity(reader, vulkan):
    for key in ("luid", "pci"):
        if reader.get(key) and reader[key].lower() == (vulkan.get(key) or "").lower():
            return f"{key}:{reader[key].lower()}"
    raise ValueError("unverified reader identity")


def execution(log, layers, device, identity, size, *, text_verified=1):
    if type(text_verified) is not int or text_verified not in (0, 1):
        raise ValueError("invalid input verification mode")
    offload = re.findall(r"^load_tensors: offloaded (\d+)/37 layers to GPU$", log, re.M)
    records = [line.split()[1:] for line in log.splitlines() if line.startswith("qwen3_logits ")]
    expected = dict(device=device, id=identity, requested_gpu_layers=layers, n_ctx=256,
                    n_batch=256, n_ubatch=256, n_threads=6, n_threads_batch=6, type_k="f16",
                    type_v="f16", n_vocab=size, first_logit=128, last_logit=254, text_verified=text_verified)
    if (offload != [str(layers)] or len(records) != 1 or
            sorted(records[0]) != sorted(f"{k}={v}" for k, v in expected.items())):
        raise ValueError("unexpected reader configuration or layer placement")
    # op_offload can promote an operation without moving the resident weights.
    placement = ["CPU"] * (37 - layers) + [device] * layers
    assignments = re.findall(r"^load_tensors: layer +(\d+) assigned to device (\w+), is_swa = 0$", log, re.M)
    if assignments != [(str(i), d) for i, d in enumerate(placement)]:
        raise ValueError("unexpected layer assignment")
    projections = "attn_q attn_k attn_v attn_output ffn_gate ffn_up ffn_down".split()
    owners = {f"blk.{i}.{p}.weight": placement[i] for i in range(36) for p in projections}
    owners["output.weight"] = placement[36]
    products = re.findall(r"^qwen3_matmul weight=(\S+) backend=(\w+)$", log, re.M)
    if (len(products) != len(owners) or len(products) != log.count("qwen3_matmul ") or
            dict(products).keys() != owners.keys() or
            any(backend not in (device, owners[name]) for name, backend in products)):
        raise ValueError("missing, duplicate or misplaced Qwen3 matrix product")
    return dict(expected, reported_offload=int(offload[0]), layer_assignment=placement,
                matmul=dict(products), gpu_products=sum(d == device for _, d in products))


def paired(directory, left, right, ids, metadata):
    """Check all bytes again when reopening the pair. Inputs belong to this fresh run."""
    book = DocumentScores()
    mask = np.zeros(256, bool)
    mask[ROWS] = True
    p, q = (read_logits(directory / f"{name}.bin", metadata[name]["vocab_size"])
            for name in (left, right))
    record = book.add(DOC, p, q, ids, mask, metadata[left], metadata[right])
    return dict(record=record, metrics=book.metrics(), max_logit_delta=float(np.max(np.abs(p - q))))


def check_source(source, teacher, runtime):
    """Require the reference, converted teacher and tokenizer to describe this one window."""
    lock = json.loads((ROOT / "experiments/fisher/pilot-window.json").read_bytes())
    pin = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
    sample = source.get("weight_sample")
    if (source.get("precision") != "BF16 weights, FP32 compute and logits" or
            not isinstance(sample, dict) or sample.get("tensors") != 399 or
            type(sample.get("elements")) is not int or sample["elements"] < 399 or
            type(sample.get("different")) is not int or not 0 <= sample["different"] <= sample["elements"] or
            type(sample.get("max_abs")) not in (int, float) or not 0 <= sample["max_abs"] < float("inf") or
            bool(sample["different"]) != bool(sample["max_abs"])):
        raise ValueError("invalid reference precision or conversion sample")
    if (source.get("source_sha256") != lock["source_sha256"] or
            source.get("gguf_sha256") != pin["bf16_sha256"] or
            source.get("tokens_sha256") != lock["ids_sha256"] or
            source.get("rows") != len(ROWS) or source.get("vocab") != 151936 or
            teacher.get("doc_id") != DOC or teacher.get("rows") != ROWS or
            teacher.get("model_sha256") != source["gguf_sha256"] or
            teacher.get("ids_sha256") != source["tokens_sha256"] or
            teacher.get("vocab_size") != source["vocab"] or
            teacher.get("vocab_sha256") != lock["vocab_sha256"] or
            teacher.get("runtime_sha256") != digest(runtime) or
            runtime.get("tokenizer") != TOKENIZER or runtime.get("text") != PILOT_TEXT):
        raise ValueError("pilot source, conversion or window mismatch")


def compare_source(directory, reference, output):
    """Compare safetensors FP32 forward to the reopened GGUF without loading another model."""
    source = json.loads((reference / "source.json").read_bytes())
    teacher = json.loads((directory / "bf16.json").read_bytes())
    runtime = json.loads((directory / "runtime.json").read_bytes())
    check_source(source, teacher, runtime)
    if (directory / "ids.bin").stat().st_size != 1024:
        raise ValueError("unexpected token file size")
    ids = np.fromfile(directory / "ids.bin", dtype="<i4")
    p = read_logits(reference / "source.bin", source["vocab"])
    q = read_logits(directory / "bf16.bin", source["vocab"])
    source_meta = dict(teacher, model_sha256=digest(source["source_sha256"]),
                       logits_sha256=source["logits_sha256"])
    book = DocumentScores()
    mask = np.zeros(256, bool)
    mask[ROWS] = True
    observation = book.add(DOC, p, q, ids, mask, source_meta, teacher)
    delta = np.abs(p - q)
    result = dict(record=observation, metrics=book.metrics(), source_report_sha256=digest(source),
                  max_logit_delta=float(delta.max()), mean_logit_delta=float(delta.mean(dtype=np.float64)))
    write_once(output, result)
    return result


def replay(directory, build, gpu):
    from tokenizers import Tokenizer
    sys.path.insert(0, str(ROOT / "tools"))
    from qwen3_trellis import gguf, LLAMA_BUILD
    from quant_amd.device import certify_device

    directory.mkdir(parents=True, exist_ok=False)
    pin = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
    model_paths = {"bf16": build / "Qwen3-8B-BF16.gguf", "a0": build / "Qwen3-8B-FisherPilot.gguf"}
    hashes = {"bf16": pin["bf16_sha256"], "a0": pin["control_sha256"]}
    text = build / "qwen3-eval/heldout.txt"
    tokenizer = build / "Qwen3-8B/tokenizer.json"
    if file_digest(text) != PILOT_TEXT or file_digest(tokenizer) != TOKENIZER:
        raise ValueError("historical window or tokenizer changed")
    tokens = Tokenizer.from_file(str(tokenizer)).encode(text.read_bytes().decode(), add_special_tokens=False)
    ids = np.asarray(tokens.ids[:256], dtype="<i4")
    inputs = directory / "ids.bin"
    with inputs.open("xb") as stream:
        stream.write(ids.tobytes())
    ids_sha = file_digest(inputs)
    vocabs = {}
    for key, path in model_paths.items():
        if file_digest(path) != hashes[key]:
            raise ValueError(f"unexpected model: {key}")
        vocabs[key] = vocabulary(gguf.GGUFReader(path).fields)
    size, vocab_sha = vocabs["bf16"]
    if vocabs["a0"] != vocabs["bf16"] or size != 151936:
        raise ValueError("unaligned Qwen3 vocabularies")

    adapter = certify_device(gpu)
    device = adapter.reader_name
    identity = reader_identity(adapter.reader_ids, adapter.vulkan)
    exe = LLAMA_BUILD / "bin/qwen3_logits.exe"
    binaries = {name: file_digest(exe.parent / name) for name in
                (exe.name, "ggml.dll", "llama.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll")}
    runtime = dict(device=asdict(adapter), reader=binaries, tokenizer=TOKENIZER, text=PILOT_TEXT,
                   source_pin=file_digest(ROOT / "deps/sources.lock.json"),
                   environment={k: v for k, v in os.environ.items() if k.startswith("GGML_VK_")})
    write_once(directory / "runtime.json", runtime)
    metadata = {}
    for name, key, layers in (("bf16", "bf16", 34), ("bf16_repeat", "bf16", 34),
                              ("a0", "a0", 37), ("a0_repeat", "a0", 37), ("common", "a0", 34)):
        output = directory / f"{name}.bin"
        path = model_paths[key]
        log = directory / f"{name}.log"
        print(f"{name} {layers} {device}", flush=True)
        with log.open("xb") as stream:
            subprocess.run([exe, path, str(layers), device, identity, inputs, output, text],
                           check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
        config = execution(log.read_text(encoding="utf-8", errors="replace"), layers, device, identity, size)
        read_logits(output, size)
        if file_digest(inputs) != ids_sha or file_digest(text) != PILOT_TEXT:
            raise ValueError("window changed during replay")
        metadata[name] = dict(doc_id=DOC, rows=ROWS, ids_sha256=ids_sha, vocab_size=size,
                              vocab_sha256=vocab_sha, model_sha256=hashes[key], config=config,
                              runtime_sha256=digest(runtime), logits_sha256=file_digest(output))
        write_once(directory / f"{name}.json", metadata[name])
    if any(file_digest(p) != hashes[k] for k, p in model_paths.items()) or any(
            file_digest(exe.parent / name) != checksum for name, checksum in binaries.items()):
        raise ValueError("model or reader changed during replay")
    scores = {f"{a}_to_{b}": paired(directory, a, b, ids, metadata) for a, b in
              (("bf16", "bf16_repeat"), ("a0", "a0_repeat"), ("bf16", "a0"),
               ("bf16", "common"), ("a0", "common"))}
    write_once(directory / "scores.json", scores)
    for name, result in scores.items():
        print(name, result["metrics"]["mean_kl"], result["metrics"]["ppl_ratio"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--gpu", default="auto")
    args = parser.parse_args()
    replay(args.out, args.build, args.gpu)
