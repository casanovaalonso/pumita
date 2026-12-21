"""Run a pinned synthetic or development task manifest through qwen3_generate."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

from . import spanish, tasks
from .data import TOKENIZER
from .manifest import digest, file_digest, write_once
from .replay import ROOT, reader_identity, vocabulary


@dataclass(frozen=True)
class Backend:
    exe: Path
    tokenizer: object
    eos: int
    device: str
    identity: str
    files: dict
    details: dict


def _check(path, pin):
    if file_digest(path) != pin:
        raise ValueError(f"unexpected file: {path.name}")


def _backend(model, config):
    from tokenizers import Tokenizer
    sys.path.insert(0, str(ROOT / "tools"))
    from qwen3_trellis import gguf, LLAMA_BUILD
    from quant_amd.device import certify_device

    lock = json.loads((ROOT/"experiments/fisher/pilot-window.json").read_bytes())
    source = Path(config.get("build", ROOT/"build")) / "Qwen3-8B"
    binaries = LLAMA_BUILD/"bin"
    files = {name: binaries/name for name in (
        "qwen3_generate.exe", "qwen3_choices.exe", "ggml.dll", "llama.dll", "ggml-base.dll",
        "ggml-cpu.dll", "ggml-vulkan.dll")}
    files.update(tokenizer=source/"tokenizer.json", hf_config=source/"config.json",
                 source_lock=ROOT/"deps/sources.lock.json")
    _check(files["tokenizer"], TOKENIZER)
    _check(files["hf_config"], lock["source_sha256"]["config.json"])
    eos = json.loads(files["hf_config"].read_bytes())["eos_token_id"]
    tokenizer = Tokenizer.from_file(str(files["tokenizer"]))
    if tokenizer.padding or tokenizer.truncation:
        raise ValueError("padding or truncation would alter prompt IDs")
    if vocabulary(gguf.GGUFReader(model).fields) != (tasks.VOCAB_SIZE, lock["vocab_sha256"]):
        raise ValueError("model vocabulary differs from reference")
    adapter = certify_device(config.get("gpu", "auto"))
    details = dict(adapter=asdict(adapter), vocabulary=lock["vocab_sha256"],
                   environment={k: v for k, v in os.environ.items() if k.startswith("GGML_VK_")})
    return Backend(files["qwen3_generate.exe"], tokenizer, eos, adapter.reader_name,
                   reader_identity(adapter.reader_ids, adapter.vulkan), files, details)


def _validate(manifest, config):
    if (set(manifest) != {"split", "rows"} or manifest["split"] not in ("synthetic", "dev")
            or digest(manifest) != config["manifest_sha256"]):
        raise ValueError("expected pinned development manifest")
    rows = manifest["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty task list")
    local = {row["id"]: row for row in spanish.spanish_manifest()["rows"]}
    seen = set()
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("invalid or duplicate task ID")
        seen.add(key)
        expected = {"id", "domain", "question", "answer"}
        if row["domain"] == "mmlu":
            expected.update(("subject", "choices"))
            if type(row["answer"]) is not int or row["answer"] not in range(4):
                raise ValueError("MMLU reference must be the option index")
        elif row["domain"] == "gsm8k":
            tasks.parse_answer(row["answer"])
        elif row["domain"] == "local_es":
            if manifest["split"] != "dev" or local.get(key) != row:
                raise ValueError("expected an original Spanish development instruction")
        else:
            raise ValueError("unsupported task")
        if set(row) != expected:
            raise ValueError("unexpected task fields")
        tasks.render_prompt(row)
    if type(config["layers"]) is not int or not 0 <= config["layers"] <= 37:
        raise ValueError("expected explicit GPU layer count")
    return rows


def _prepare(rows, backend, records):
    def encode(text):
        return backend.tokenizer.encode(text, add_special_tokens=False).ids

    if type(backend.eos) is not int or not 0 <= backend.eos < tasks.VOCAB_SIZE:
        raise ValueError("invalid reference EOS")
    reference = dict(zip(tasks.OPTION_LABELS, ([i] for i in tasks.PILOT_OPTION_IDS)))
    options = tasks.option_tokens(encode, reference.__getitem__)
    payload = bytearray(struct.pack("<4s6i", b"QG01", len(rows), backend.eos, *options))
    context = 0
    prompts = []
    for row, record in zip(rows, records, strict=True):
        kind = int(row["domain"] != "mmlu")
        text = tasks.render_prompt(row)
        ids = encode(text)
        reserve = kind * tasks.MAX_NEW_TOKENS
        tasks.check_context(ids, limit=40960, reserve=reserve)
        context = max(context, len(ids) + reserve)
        raw = text.encode("utf-8")
        payload += struct.pack("<3i", kind, len(ids), len(raw))
        payload += struct.pack(f"<{len(ids)}i", *ids) + raw
        template = dict(row, question="{question}")
        if not kind:
            template.update(subject="subject", choices=[f"{{choice{i}}}" for i in range(4)])
        record.update(prompt_sha256=sha256(raw).hexdigest(), tokens_sha256=digest(ids),
                      prompt_count=len(ids), template_sha256=digest(tasks.render_prompt(template)))
        prompts.append(ids)
    return payload, prompts, ((context + 255)//256)*256


def _trace(log, backend, layers, context):
    batch = min(context, 512)
    runtime = (f"qwen3_runtime n_batch={batch} n_ubatch={batch} "
               "n_threads=6 n_threads_batch=6 type_k=f16 type_v=f16")
    expected = (f"qwen3_generate device={backend.device} id={backend.identity} "
                f"requested_gpu_layers={layers} n_ctx={context} n_vocab={tasks.VOCAB_SIZE} "
                f"eos_id={backend.eos} option_ids=" + ",".join(map(str, tasks.PILOT_OPTION_IDS)))
    if ([s for s in log.splitlines() if s.startswith("qwen3_generate ")] != [expected]
            or [s for s in log.splitlines() if s.startswith("qwen3_runtime ")] != [runtime]
            or re.findall(r"^load_tensors: offloaded (\d+)/37 layers to GPU$", log, re.M) != [str(layers)]):
        raise ValueError("invalid device, offload, context, EOS or option trace")


def _parse(stream, rows, prompts, backend, context):
    def take(fmt):
        layout = struct.Struct("<" + fmt)
        raw = stream.read(layout.size)
        if len(raw) != layout.size:
            raise ValueError("truncated reader output")
        return layout.unpack(raw)

    if take("4s2i") != (b"QO01", len(rows), context):
        raise ValueError("wrong output header")
    results = []
    for i, (row, ids) in enumerate(zip(rows, prompts, strict=True)):
        index, kind, kv_max, reason, count = take("5i")
        tasks.check_fresh_cache(kv_max + 1)
        if (index != i or kind != int(row["domain"] != "mmlu")
                or take(f"{len(ids)}i") != tuple(ids)):
            raise ValueError("prompt index, task or token mismatch")
        if kind == 0:
            logits = take("4f")
            if count or reason or not all(map(math.isfinite, logits)):
                raise ValueError("invalid choice result")
            prediction = logits.index(max(logits))
            results.append(dict(prediction=prediction, option_logits=list(logits),
                                status="correct" if prediction == row["answer"] else "incorrect",
                                stop_reason="choices", token_count=0))
        else:
            if not 1 <= count <= tasks.MAX_NEW_TOKENS:
                raise ValueError("invalid generation length")
            generated = list(take(f"{count}i"))

            def decode(seq):
                # tokenizers silently drops unassigned GGUF padding IDs. Never
                # let that omission turn malformed output into a valid answer.
                if any(backend.tokenizer.id_to_token(t) is None for t in seq):
                    return ""
                return backend.tokenizer.decode(seq, skip_special_tokens=False)

            score = tasks.score_generation(row["answer"], generated, backend.eos,
                                           decode=decode, domain=row["domain"])
            if reason != (1 if score.stop_reason == "eos" else 2):
                raise ValueError("stop reason contradicts token trace")
            results.append(dict(asdict(score), generated_ids=generated))
    if stream.read(1):
        raise ValueError("trailing bytes in output")
    return results


def _publish_records(path, records):
    with path.open("xb") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False).encode() + b"\n")
    return file_digest(path)


def _summary(records):
    metrics = {}
    for domain in sorted({r["domain"] for r in records}):
        statuses = [r["status"] for r in records if r["domain"] == domain]
        counts = {key: statuses.count(key) for key in ("correct", "incorrect", "invalid", "truncated")}
        metrics[domain] = dict(counts, count=len(statuses), accuracy=counts["correct"]/len(statuses))
    return metrics


def run_tasks(model, manifest, config) -> Path:
    """Run once in a new directory. A missing summary invalidates the run."""
    rows = _validate(manifest, config)
    model, out = Path(model), Path(config["out"])
    out.mkdir(parents=True, exist_ok=False)
    path, log = out/"records.jsonl", out/"reader.log"
    inputs, output = out/"input.bin", out/"output.bin"
    layers = config["layers"]
    records = [dict(id=r["id"], domain=r["domain"], parser_version=tasks.PARSER_VERSION,
                    model_sha256=config["model_sha256"], manifest_sha256=config["manifest_sha256"])
               for r in rows]
    try:
        _check(model, config["model_sha256"])
        backend = _backend(model, config)
        payload, prompts, context = _prepare(rows, backend, records)
        with inputs.open("xb") as stream:
            stream.write(payload)
        files = dict(backend.files, parser=Path(tasks.__file__), runner=Path(__file__),
                     spanish=Path(spanish.__file__),
                     prompt=Path(__file__).parent/"data.py", gsm8k=tasks._GSM8K_TEMPLATE)
        pins = {k: file_digest(p) for k, p in files.items()}
        input_hash = sha256(payload).hexdigest()
        runtime = dict(split=manifest["split"], manifest_sha256=config["manifest_sha256"],
                       model_sha256=config["model_sha256"], layers=layers, context=context,
                       eos_id=backend.eos, option_ids=tasks.PILOT_OPTION_IDS,
                       device=backend.device, identity=backend.identity, details=backend.details,
                       input_sha256=input_hash, files=pins)
        runtime_hash = write_once(out/"runtime.json", runtime)
        _check(inputs, input_hash)
        with log.open("xb") as stream:
            subprocess.run([backend.exe, model, str(layers), backend.device, backend.identity, inputs, output],
                           check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=300*len(rows))
        log_hash, output_hash = file_digest(log), file_digest(output)
        _trace(log.read_text(encoding="utf-8", errors="replace"), backend, layers, context)
        with output.open("rb") as stream:
            results = _parse(stream, rows, prompts, backend, context)
        for key, file in files.items():
            _check(file, pins[key])
        for file, pin in ((model, config["model_sha256"]), (inputs, input_hash),
                          (output, output_hash), (log, log_hash), (out/"runtime.json", runtime_hash)):
            _check(file, pin)
    except Exception as exc:
        for record in records:
            record.update(prediction=None, token_count=None, status="infrastructure_error",
                          stop_reason="infrastructure_error", error_type=type(exc).__name__)
        _publish_records(path, records)
        raise
    for record, result in zip(records, results, strict=True):
        record.update(result)
    records_hash = _publish_records(path, records)
    write_once(out/"summary.json", dict(tasks=_summary(records), runtime_sha256=runtime_hash,
                                        records_sha256=records_hash, output_sha256=output_hash,
                                        log_sha256=log_hash))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True, help="Canonical JSON digest")
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--build", type=Path, default=ROOT/"build")
    options = vars(parser.parse_args())
    model_path = options.pop("model")
    manifest_path = options.pop("manifest")
    print(run_tasks(model_path, json.loads(manifest_path.read_bytes()), options))
