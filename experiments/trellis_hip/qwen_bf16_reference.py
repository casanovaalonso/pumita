"""Independent BF16 development reference. Run only with exclusive access to the GPU."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

from qwen_bf16_forward import (PREFIX, WIDTH, WINDOW, as_raw, digest, forward_window,
                               load_inventory, load_layer, q, teacher_runtime, tensor)
from qwen_bf16_encode import atomic_write

EVAL = "46573d363a73bae44f314eb6ebb3ff2092e2fce0b2e8be244b0197c643b71e84"


def export_rows(hidden, tokens, head, output, first=128):
    """Emit the same binary representation as Caldera's score_top=0."""
    vocab, width = head.shape
    if (hidden.shape != (*tokens.shape, width) or hidden.dtype != np.uint16
            or tokens.ndim != 2 or not tokens.size or tokens.dtype.kind not in "iu"
            or not 0 <= first < tokens.shape[1]-1 or tokens.min() < 0 or tokens.max() >= vocab):
        raise ValueError("Invalid BF16 scoring geometry")
    row = np.empty(tokens.shape[1]-first-1, dtype=[
        ("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (vocab,))])
    row["pos"] = np.arange(first, tokens.shape[1]-1)
    with output.open("xb") as f:
        for x, ids in zip(hidden, tokens, strict=True):
            state = torch.from_numpy(x[first:-1].copy()).view(torch.bfloat16).to(head.device)
            lp = torch.nn.functional.linear(state, head).float().log_softmax(dim=-1)
            if not torch.isfinite(lp).all().item():
                raise ValueError("Nonfinite BF16 teacher score")
            row["target"] = ids[first+1:]
            row["lp"] = lp.cpu().numpy()
            row.tofile(f)


def mixer(root, inv, cfg, device):
    with torch.device("meta"):
        module = q.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    weights = {k: tensor(root, inv, PREFIX+"hyper_connection_mixer."+k, device)
               for k in module.state_dict()}
    module.load_state_dict(weights, assign=True, strict=True)
    return module.eval()


def advance(root, inv, cfg, device, rope, data, tokens, batch, layer_id, previous):
    start = perf_counter()
    module = load_layer(root, inv, cfg, layer_id, device)
    path = data/f"state-{layer_id%2}.raw"
    if layer_id == 0:
        embed = tensor(root, inv, PREFIX+"embed_tokens.weight", device)
    else:
        source_path = data/f"state-{(layer_id-1)%2}.raw"
        if digest(source_path) != previous:
            raise ValueError("Reference residual changed")
        source = np.memmap(source_path, "<u2", "r").reshape(*tokens.shape, WIDTH*cfg.hc_count)
    if layer_id == cfg.num_hidden_layers-1:
        final = mixer(root, inv, cfg, device)
        path = data/"hidden.bf16"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        for i in range(0, len(tokens), batch):
            sl = slice(i, i+batch)
            ids = torch.from_numpy(tokens[sl]).to(device=device, dtype=torch.long)
            state = (embed[ids].repeat(1,1,cfg.hc_count) if layer_id == 0 else
                     torch.from_numpy(source[sl].copy()).view(torch.bfloat16).to(device))
            output, _, _ = forward_window(module, cfg, rope, ids, state)
            if layer_id == cfg.num_hidden_layers-1:
                output = final(output)
            as_raw(output).tofile(stream)
            if (i+len(ids)) % 128 == 0:
                print("Reference", layer_id, i+len(ids), "windows", flush=True)
    tmp.replace(path)
    return digest(path), perf_counter()-start


def selection(out, tokens, start, count, probe):
    """Keep short development probes separate from full reference receipts."""
    if not 0 <= start < start + count <= len(tokens) or count > 64:
        raise ValueError("Invalid reference window range")
    group = slice(start, start+count)
    if probe:
        return out/f"probe-reference-{start}-{count}", tokens[group], slice(None)
    return out/"reference", tokens, group


@torch.inference_mode()
def run(args):
    hip_version, hip_sha256 = teacher_runtime()
    inv = load_inventory(args.root, args.inventory or args.out/"inventory.json")
    path = (args.corpus_export or args.out/"corpus")/"eval.i32"
    if digest(path) != EVAL:
        raise ValueError("Wrong development windows")
    tokens = np.fromfile(path, dtype="<i4").reshape(2048, WINDOW)
    cfg = q.Qwen4MoeTextConfig.from_pretrained(args.root, local_files_only=True)
    cfg._attn_implementation = cfg._experts_implementation = "eager"
    if (cfg.num_hidden_layers, cfg.hidden_size, cfg.hc_count, cfg.vocab_size) != (40, WIDTH, 4, 248320):
        raise ValueError("Unexpected model geometry")
    if torch.cuda.device_count() != 1 or "9070 XT" not in torch.cuda.get_device_name(0):
        raise ValueError("Expected the RX 9070 XT")
    data, tokens, group = selection(args.out, tokens, args.start, args.count, args.probe)
    data.mkdir(exist_ok=True)
    rope = q.Qwen4MoeTextRotaryEmbedding(cfg).to("cuda")
    previous = None
    for i in range(cfg.num_hidden_layers):
        receipt = data/f"stage-{i:02}.json"
        identity = dict(layer=i, eval_sha256=EVAL, index_sha256=inv["index_sha256"],
                        revision=inv["revision"], parent=previous, batch=args.batch,
                        hip_runtime=hip_version, hip_sha256=hip_sha256,
                        torch=str(torch.__version__), transformers=transformers.__version__)
        if args.probe:
            identity.update(probe_start=args.start, probe_count=args.count)
        if receipt.exists():
            record = json.loads(receipt.read_bytes())
            if any(record.get(k) != v for k,v in identity.items()):
                raise ValueError(f"Unmatched reference stage {i}")
            previous = record["sha256"]
            continue
        if args.rows and not args.probe:
            raise ValueError("Complete the BF16 backbone pass before exporting rows")
        previous, seconds = advance(args.root, inv, cfg, "cuda", rope, data, tokens, args.batch, i, previous)
        atomic_write(receipt, json.dumps(dict(identity, sha256=previous, seconds=seconds), indent=2).encode())
        print("Reference stage", i, seconds, previous, flush=True)
    if digest(data/"hidden.bf16") != previous:
        raise ValueError("Unexpected final hidden states")
    if args.rows:
        hidden = np.memmap(data/"hidden.bf16", "<u2", "r").reshape(*tokens.shape, WIDTH)
        head = tensor(args.root, inv, "lm_head.weight", "cuda")
        if head.shape != (cfg.vocab_size, WIDTH):
            raise ValueError("Wrong teacher head dimensions")
        export_rows(hidden[group], tokens[group], head, args.rows)
        print("BF16 rows", args.start, args.count, digest(args.rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("build/Qwen4-35B-A3B-BF16"))
    p.add_argument("--out", type=Path, default=Path("build/qwen4-bf16-full"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--rows", type=Path, help="New binary file for the selected score rows")
    p.add_argument("--probe", action="store_true", help="Run the backbone only for --start/--count in a separate directory")
    p.add_argument("--corpus-export", type=Path, help="Directory containing the pinned eval.i32")
    p.add_argument("--inventory", type=Path, help="Verified BF16 inventory from the matching snapshot")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=16)
    args = p.parse_args()
    if not (0 <= args.start and 1 <= args.count <= 64 and args.start+args.count <= 2048 and 1 <= args.batch <= 64):
        p.error("Invalid reference window range or batch size")
    if args.rows and (args.rows.exists() or not args.rows.parent.is_dir()):
        p.error("Use a new score path with an existing parent")
    args.out.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (args.out/"gpu.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(args)
