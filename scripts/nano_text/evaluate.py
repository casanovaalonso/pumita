"""Offline, paired end-to-end text evaluation of H64 against the pinned Nano release."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from pumita.adapters.mistral5_nano import Mistral5NanoAdapter
from pumita.storage import atomic, canonical, digest, read

from ..mistral_calibration import TEKKEN_SHA256
from .archive import Archive
from .capture import batches, forward, revision
from .metrics import score_pair
from .residual import final_read


def inputs(data, control_size):
    docs = data["documents"]
    # Preserve the replay batch. Bucket only the multiple-choice questions.
    qs = sorted(data["questions"], key=lambda q: len(q["ids"]))
    opts = data["options"]
    if (
        data["tokenizer"] != TEKKEN_SHA256
        or len(opts) != 4
        or len(set(opts)) != 4
        or not all(1000 <= k < 262144 for k in opts)
    ):
        raise ValueError("Wrong tokenizer or letter IDs")
    if (
        len(docs) < control_size
        or not qs
        or not all(0 <= q["answer"] < 4 and q["overlap32"] == 0 for q in qs)
    ):
        raise ValueError("Missing or overlapping evaluation prompts")
    if any((d["split"] == "control") != (i < control_size) for i, d in enumerate(docs)):
        raise ValueError("Control documents must be the first batch")
    windows = []
    indices = []
    for row in docs + qs:
        ids = np.asarray(row["ids"])
        if (
            ids.ndim != 1
            or not 2 <= len(ids) <= 2048
            or ids.dtype.kind not in "iu"
            or not (1000 <= ids.min() and ids.max() < 262144)
        ):
            raise ValueError("Unexpected token window")
        windows.append(ids.astype("<u4"))
    for d in docs:
        indices.extend([True] * (len(d["ids"]) - 1) + [False])
    for q in qs:
        indices.extend([False] * (len(q["ids"]) - 1) + [True])
    return docs, qs, windows, np.flatnonzero(indices)


def partitions(windows, doc_count):
    specs = list(batches(windows[:doc_count], 32))
    pos = sum(map(len, windows[:doc_count]))
    # Limit temporary fp32 attention and recurrent buffers even for long questions.
    first = doc_count
    while first < len(windows):
        n = 1
        while n < 32 and first + n < len(windows) and len(windows[first + n]) * (n + 1) <= 8192:
            n += 1
        group = windows[first : first + n]
        specs.extend(batches(group, n, pos))
        pos += sum(map(len, group))
        first += n
    return specs


def replay(captures, ordinal, latent, ids):
    stem = captures / "dev" / f"layer-{ordinal:02}"
    meta = read(stem.with_suffix(".json"))
    for name, value in (("inputs", latent.float()), ("ids", ids)):
        path = stem.with_suffix(f".{name}.npy")
        if digest(path) != meta[name + "_sha256"]:
            raise ValueError("Changed control")
        expected = np.load(path, allow_pickle=False)
        if not np.array_equal(expected, value.cpu().numpy()):
            raise ValueError(f"Original {name} differs from control at layer {ordinal}")


def route_delta(ids, expected):
    # Compare sets independently of the order of the ten selected experts.
    shared = (ids[:, :, None] == expected[:, None, :]).any(2).sum(1)
    return dict(tokens=len(ids), shared=int(shared.sum()), same_set=int((shared == 10).sum()))


@torch.inference_mode()
def evaluate(source, archive, table, captures, inputs_file, out):
    if not torch.version.hip:
        raise ValueError("Expected PyTorch ROCm")
    code = revision()
    raw = inputs_file.read_bytes()
    eval_hash = hashlib.sha256(raw).hexdigest()
    data = read(inputs_file)
    docs, qs, windows, indices = inputs(data, 32)
    source_model = Mistral5NanoAdapter(source, captures / "fit")
    fit = read(captures / "fit" / "layer-00.json")
    dev = read(captures / "dev" / "layer-00.json")
    if (
        fit["teacher"]["corpus_sha256"] != data["fit"]
        or dev["teacher"]["batch"] != 32
        or sum(map(len, windows[:32])) != dev["tokens"]
    ):
        raise ValueError("Wrong calibration or control")
    print("Checking original shards, calibration and export receipts", flush=True)
    identity = source_model.identity
    if source_model.source_identity != read(captures / "complete.json")["source"]:
        raise ValueError("Wrong source")
    bank = Archive(archive, table, identity)
    out.mkdir(parents=True, exist_ok=False)
    descriptor = dict(
        inputs=eval_hash,
        source=source_model.source_identity,
        calibration=identity,
        archive=bank.meta["fingerprint"],
        manifest=digest(archive / "manifest.json"),
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        code=code,
        documents=len(docs),
        questions=len(qs),
    )
    atomic(out / "protocol.json", canonical(descriptor))
    specs = partitions(windows, len(docs))
    selected = torch.from_numpy(indices).cuda()
    ref_routes = {}
    deltas = []
    text_tokens = sum(len(d["ids"]) for d in docs)

    def run(name, weights):
        print(name, len(windows), "windows", sum(map(len, windows)), "tokens", flush=True)

        def observe(ordinal, latent, ids, info):
            saved = ids.cpu().to(torch.int16)
            if weights is None:
                stop = dev["tokens"]
                replay(captures, ordinal, latent[:stop], ids[:stop])
                ref_routes[ordinal] = saved
            else:
                ref = ref_routes[ordinal]
                if not ordinal and not torch.equal(ref, saved):
                    raise ValueError("Routing changed before the first expert")
                deltas.append(
                    dict(
                        layer=ordinal,
                        physical=info["physical"],
                        text=route_delta(saved[:text_tokens], ref[:text_tokens]),
                        questions=route_delta(saved[text_tokens:], ref[text_tokens:]),
                    )
                )

        state, w, logs = forward(source_model, windows, specs, observe, bank=weights)
        pieces = []
        for ids in selected.split(4096):
            h = final_read(state.index_select(0, ids).unsqueeze(0), w)[0]
            if not torch.isfinite(h).all() or (h.abs().amax(dim=1) == 0).any():
                raise ValueError("Nonfinite or empty readout")
            pieces.append(h.cpu())
        del state
        hidden = torch.cat(pieces)
        atomic(out / (name + ".json"), canonical(logs))
        return hidden, w

    a, _ = run("mxfp4", None)
    b, w = run("h64", bank)
    if len(bank.checked) != 56 or len(deltas) != 28:
        raise ValueError("Incomplete decoder checks")
    summary, details = score_pair(a, b, w("output.weight"), docs, qs, data["options"])
    if code != revision() or digest(inputs_file) != eval_hash or source_model.identity != identity:
        raise ValueError("Evaluation inputs changed")
    summary.update(protocol=descriptor, decoder_checks=len(bank.checked), replay_layers=len(ref_routes))
    atomic(out / "details.json", canonical(dict(routes=deltas, **details)))
    atomic(out / "results.json", canonical(summary))
    print(summary["text"]["fresh"]["overall"], summary["choice"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "archive", "table", "captures", "inputs_file", "out"):
        parser.add_argument(key, type=Path)
    evaluate(**vars(parser.parse_args()))
