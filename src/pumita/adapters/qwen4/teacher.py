"""Layer-streamed Qwen4 teacher. Save actual router inputs, routes and rolling residuals."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as q

from pumita.storage import digest, read

from ._captures import FIT_SHA256 as FIT
from ._ple import ShardedEmbedding
from ._shards import load_inventory

PREFIX = "model.language_model."
WIDTH = 2048
WINDOW = 256


def forward_window(layer, cfg, rope, tokens, state):
    """Match Qwen4MoeTextModel.forward for independent, unpadded sequences."""
    captured = []

    def router_hook(_, inputs, outputs):
        captured.append((inputs[0], outputs[2]))

    position = torch.arange(tokens.shape[1], device=tokens.device)[None, None, :].expand(3, len(tokens), -1)
    args = dict(config=cfg, inputs_embeds=state[..., : cfg.hidden_size], attention_mask=None, cache=None)
    # Qwen4MoeTextConfig normalizes full_attention to indexed_attention.
    # Construct the same QSA mask as Qwen4MoeTextModel.forward.
    mask = q.create_compression_mask(**args)
    conv_mask = q.create_recurrent_attention_mask(**args)
    if conv_mask is not None:
        raise ValueError("Unpadded windows must have no recurrent mask")
    with layer.mlp.gate.register_forward_hook(router_hook):
        result = layer(
            state,
            position_embeddings=rope(state, position),
            attention_mask=mask,
            conv_mask=conv_mask,
            cache=None,
            ple_input_ids=tokens,
        )
    ((inputs, ids),) = captured
    return result, inputs, ids


def tensor(root, inv, key, device):
    entry = inv["tensors"][key]
    with safe_open(root / entry["file"], framework="pt", device="cpu") as f:
        value = f.get_tensor(key)
        if value.is_floating_point():
            value = value.to(device=device, dtype=torch.bfloat16)
        else:
            value = value.to(device)
    return value


def load_layer(root, inv, cfg, i, device):
    with torch.device("meta"):
        layer = q.Qwen4MoeTextDecoderLayer(cfg, i)
    prefix = f"{PREFIX}layers.{i}."
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ShardedEmbedding(root)
    state = {}
    for key, target in layer.state_dict().items():
        value = tensor(root, inv, prefix + key, device)
        if value.shape != target.shape or (not target.is_floating_point() and value.dtype != target.dtype):
            raise ValueError(f"Wrong tensor geometry for {prefix + key}")
        state[key] = value
    layer.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in [*layer.parameters(), *layer.buffers()]):
        raise ValueError("Unloaded parameter or buffer")
    return layer.eval()


def as_raw(t):
    if t.dtype != torch.bfloat16 or not torch.isfinite(t).all().item():
        raise ValueError("Invalid BF16 activations")
    return t.contiguous().view(torch.uint16).cpu().numpy()


def verify_record(directory, i, common, *, check_data=True):
    record = read(directory / f"layer-{i:02}.json")
    if not isinstance(record, dict):
        raise ValueError(f"Invalid capture receipt at layer {i}")
    for k, v in dict(common, layer=i).items():
        if record.get(k) != v:
            raise ValueError(f"Capture mismatch for {k} at layer {i}")
    if not check_data:
        return record
    for ext, key in (("bf16", "inputs_sha256"), ("ids", "ids_sha256")):
        if digest(directory / f"layer-{i:02}.{ext}") != record[key]:
            raise ValueError(f"Invalid {ext} file at layer {i}")
    return record


def capture(args, inv, cfg, rope, windows, directory, i, common, previous):
    start = perf_counter()
    device = "cuda"
    layer = load_layer(args.root, inv, cfg, i, device)
    source = None
    embed = None
    if i == 0:
        embed = tensor(args.root, inv, PREFIX + "embed_tokens.weight", device)
    else:
        residual = directory / f"state-{(i - 1) % 2}.raw"
        if digest(residual) != previous["residual_sha256"]:
            raise ValueError(f"Invalid input residual at layer {i}")
        source = np.memmap(residual, mode="r", dtype="<u2").reshape(
            len(windows), WINDOW, WIDTH * cfg.hc_count
        )
    stem = f"layer-{i:02}"
    temporary = [directory / (stem + ext + ".partial") for ext in (".bf16", ".ids", ".raw")]
    destinations = [
        directory / (stem + ".bf16"),
        directory / (stem + ".ids"),
        directory / f"state-{i % 2}.raw",
    ]
    hashes = [sha256() for _ in temporary]
    counts = np.zeros(256, dtype=np.int64)
    with (
        temporary[0].open("wb") as act,
        temporary[1].open("wb") as routes,
        temporary[2].open("wb") as residual,
    ):
        for j in range(0, len(windows), args.batch):
            sl = slice(j, j + args.batch)
            tokens = torch.from_numpy(windows[sl]).to(device=device, dtype=torch.long)
            if source is None:
                state = embed[tokens].repeat(1, 1, cfg.hc_count)
            else:
                state = torch.from_numpy(source[sl].copy()).view(torch.bfloat16).to(device)
            output, inputs, ids = forward_window(layer, cfg, rope, tokens, state)
            if inputs.shape != (tokens.numel(), WIDTH) or ids.shape != (tokens.numel(), 8):
                raise ValueError("Wrong router dimensions")
            cpu_ids = ids.cpu().numpy()
            if cpu_ids.min() < 0 or cpu_ids.max() >= 256 or not np.diff(np.sort(cpu_ids), axis=-1).all():
                raise ValueError("Invalid expert selection")
            counts += np.bincount(cpu_ids.ravel(), minlength=256)
            for stream, h, data in zip(
                (act, routes, residual),
                hashes,
                (as_raw(inputs), cpu_ids.astype("<u2"), as_raw(output)),
                strict=True,
            ):
                h.update(data)
                stream.write(data)
            if (j + len(tokens)) % 128 == 0 or j == 0:
                print(
                    "Teacher",
                    i,
                    j + len(tokens),
                    "windows",
                    round(perf_counter() - start, 2),
                    "s",
                    flush=True,
                )
    for partial, target in zip(temporary, destinations, strict=True):
        partial.replace(target)
    record = dict(
        common,
        layer=i,
        inputs_sha256=hashes[0].hexdigest(),
        ids_sha256=hashes[1].hexdigest(),
        residual_sha256=hashes[2].hexdigest(),
        seconds=perf_counter() - start,
        peak_allocated=torch.cuda.max_memory_allocated(),
        counts=counts.tolist(),
        parent_residual=previous["residual_sha256"] if previous else None,
    )
    tmp = directory / (stem + ".json.partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(directory / (stem + ".json"))
    return record


def teacher_runtime():
    from pumita.runtime.qwen_hip_sdk import load_runtime

    if str(torch.__version__) != "2.9.1+rocm7.2.1":
        raise ValueError(f"Expected AMD torch 2.9.1+rocm7.2.1, got {torch.__version__}")
    hip_bin = Path(os.environ["HIP_PATH"]).resolve() / "bin"
    with os.add_dll_directory(str(hip_bin)):
        hip, hip_version = load_runtime(hip_bin)
    return hip_version, digest(Path(hip._name))


@torch.inference_mode()
def run(args):
    hip_version, hip_sha256 = teacher_runtime()
    inv = load_inventory(args.root, args.out / "inventory.json")
    cfg = q.Qwen4MoeTextConfig.from_pretrained(args.root, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    if (cfg.num_hidden_layers, cfg.hidden_size, cfg.hc_count, cfg.ple_layer_ids) != (40, WIDTH, 4, [2]):
        raise ValueError("Unexpected Qwen4 architecture")
    if torch.cuda.device_count() != 1 or "9070 XT" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected the RX 9070 XT as the only PyTorch device")
    fit = (args.corpus or args.out / "corpus") / "fit.i32"
    if digest(fit) != FIT:
        raise ValueError("Changed calibration data")
    windows = np.fromfile(fit, dtype="<i4").reshape(1024, WINDOW)[: args.windows].copy()
    directory = args.out / ("capture" if args.windows == 1024 else f"probe-{args.windows}")
    directory.mkdir(exist_ok=True)
    common = dict(
        revision=inv["revision"],
        index_sha256=inv["index_sha256"],
        fit_sha256=sha256(windows).hexdigest(),
        tokens=windows.size,
        batch=args.batch,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        hip_runtime=hip_version,
        hip_sha256=hip_sha256,
        teacher="Qwen4MoeTextDecoderLayer BF16 eager, 256-token unpadded windows",
    )
    rope = q.Qwen4MoeTextRotaryEmbedding(cfg).to("cuda")
    previous = None
    for i in range(args.stop):
        if (directory / f"layer-{i:02}.json").exists():
            # Each bank is independently verified by the encoder. Check the
            # chain here without rereading every earlier GiB on each restart.
            record = verify_record(directory, i, common, check_data=i == args.stop - 1)
            if record["parent_residual"] != (previous["residual_sha256"] if previous else None):
                raise ValueError(f"Broken residual chain at {i}")
            previous = record
            continue
        torch.cuda.reset_peak_memory_stats()
        record = capture(args, inv, cfg, rope, windows, directory, i, common, previous)
        previous = verify_record(directory, i, common)
        print("Committed", i, record["seconds"], record["peak_allocated"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("build/Qwen4-35B-A3B-BF16"))
    p.add_argument("--out", type=Path, default=Path("build/qwen4-bf16-full"))
    p.add_argument("--corpus", type=Path, help="Verified directory containing fit.i32")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--stop", type=int, default=40, choices=range(1, 41))
    p.add_argument("--windows", type=int, default=1024)
    args = p.parse_args()
    if not (1 <= args.windows <= 1024 and 1 <= args.batch <= 64):
        p.error("Expected 1..1024 windows and 1..64 sequences per batch")
    try:
        run(args)
    except Exception:
        # A failed ROCm kernel can hang during Python shutdown on Windows.
        # Fail the child explicitly so the supervisor cannot accept a partial capture.
        import os
        import sys
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
