"""Allocate whole Qwen4 layers under the pinned STQ pack and routed payload caps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys

from qwen_bf16_encode import FIT_SHA256, ROOT, SIZE, TABLE_SHA256, TOKENS, digest, require_fields
from qwen_bf16_run import BASE_HEADER
from qwen_bf16_shards import EXPERTS, LAYERS, MID, REVISION, WIDTH, _unique, load_inventory
from qwen_caldera_eval import MODELS, WORK

H64 = 3 * SIZE
Q4_K = 3 * WIDTH * MID // 256 * 144
BANK_MANIFEST = "906c675cd7ddd375053c55fd24bd811e6d06dd7069d3de8ee9229e63177aeb4c"
BF16 = ROOT / "build/Qwen4-35B-A3B-BF16"
LAB = ROOT / "build/qwen4-importance"


def allocate(data, cap, seed=None):
    """Equal incremental cost makes top-k exact for this additive proxy."""
    require_fields(data, dict(schema="qwen4-importance-v1", tokens=TOKENS, split="fit", top_k=8,
                              revision=REVISION, fit_sha256=FIT_SHA256))
    require_fields(data.get("provenance"), dict(bank_manifest_sha256=BANK_MANIFEST,
                                                 table_sha256=TABLE_SHA256))
    scores = {}
    for row in data["layers"]:
        i, score = row["layer"], row["score"]
        if (type(i) is not int or not 0 <= i < LAYERS or i in scores
                or type(score) not in (int, float) or not math.isfinite(score) or score < 0):
            raise ValueError("Invalid layer score or ID")
        scores[i] = score
    if len(scores) != LAYERS or not any(scores.values()):
        raise ValueError("Missing or uninformative layer scores")
    base = H64 * LAYERS * EXPERTS
    delta = (Q4_K - H64) * EXPERTS
    k = (cap - base) // delta
    if not 0 < k < LAYERS:
        raise ValueError("Budget does not define a mixed pack")
    selected = (sorted(scores, key=lambda i: (-scores[i], i))[:k] if seed is None
                else random.Random(seed).sample(range(LAYERS), k))
    size = base + k * delta
    return dict(promoted=sorted(selected), seed=seed, routed_bytes=size,
                bpw=size * 8 / (LAYERS * EXPERTS * 3 * WIDTH * MID),
                unspent=cap - size)


def layout(plan):
    lines = [f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
             f"(n_expert {EXPERTS}, total {plan['routed_bytes']})",
             f"# format trellis-h64-circular-v1 table_sha256 {TABLE_SHA256}"]
    offset = 0
    for i in range(LAYERS):
        t, size = (12, Q4_K) if i in plan["promoted"] else (224, H64)
        lines.append(f"{i} {t} {t} {offset} {size} {t}")
        offset += EXPERTS * size
    if offset != plan["routed_bytes"]:
        raise ValueError("Layout size mismatch")
    return ("\n".join(lines) + "\n").encode()


def validate(chunks, count, size):
    seen = 0
    for block in chunks:
        seen += 1
        if seen > count or len(block) != size:
            raise ValueError("Invalid expert blob")
        yield block
    if seen != count:
        raise ValueError("Incomplete expert bank")


def file_size(sizes, header, alignment):
    total = header
    for size in sizes:
        total = (total + alignment - 1) // alignment * alignment + size
    return total


def enforce(size, cap):
    if size > cap:
        raise ValueError(f"Budget exceeded: {size} > {cap}")


RESERVE_BYTES = 13 * 2**30  # The frozen historical scorer needs no scratch files.


def prepare(args):
    sys.path.insert(0, str(args.fork / "tools/convert"))
    import trellis_h64 as h
    from model_file import SECTION_ALIGN

    base = MODELS["stq"]
    banks = WORK / "banks"
    with base.open("rb") as f:
        if hashlib.sha256(f.read(h.HEADER_BYTES)).hexdigest() != BASE_HEADER:
            raise ValueError("Unexpected STQ base")
    if digest(banks / "manifest.json") != BANK_MANIFEST:
        raise ValueError("Unexpected H64 bank manifest")
    hashes = h.read_manifest(banks, base=base)
    mf = h.ModelFile(str(base))
    if not all(mf.verify(k) for k in ("meta", "experts.layout")):
        raise ValueError("Invalid STQ metadata")
    cap = mf.section("experts")[1]
    h.check_stq(mf.read("experts.layout"), cap)
    raw = args.ranking.read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique)
    plan = allocate(data, cap, args.random_seed)
    plan.update(ranking_sha256=hashlib.sha256(raw).hexdigest(),
                fit_sha256=FIT_SHA256, bf16_revision=REVISION,
                bank_manifest_sha256=BANK_MANIFEST, base_header_sha256=BASE_HEADER,
                routed_cap=cap, file_cap=base.stat().st_size, ggml_sha256=digest(args.dll))
    metadata = json.loads(mf.read("meta"))
    metadata.pop("stq", None)
    metadata["name"] = metadata["gguf_kv"]["general.name"] = "Qwen4-35B-A3B H64 + Q4_K"
    layer_hashes = {str(i): "0" * 64 for i in range(LAYERS)}
    metadata["checkpoint"]["experts"] = dict(
        format="trellis-h64-q4k-layers-v1", table_sha256=TABLE_SHA256,
        bits_per_weight=plan["bpw"], layer_sha256=layer_hashes, allocation=plan.copy())
    def serialize():
        return json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    keep = {key: entry for key, entry in mf.sections.items()
            if key not in ("experts.layout", "experts", "meta")}
    table = layout(plan)
    sizes = [len(table), plan["routed_bytes"], *(s for _, s, _ in keep.values()), len(serialize())]
    plan["file_bytes"] = file_size(sizes, h.HEADER_BYTES, SECTION_ALIGN)
    enforce(plan["file_bytes"], plan["file_cap"])
    print(json.dumps(plan, indent=2), flush=True)
    if args.out is None:
        return
    from qwen_q4k import Q4K
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def check_free(written):
        enforce(plan["file_bytes"] - written + RESERVE_BYTES, shutil.disk_usage(args.out.parent).free)
    check_free(0)
    quantizer = Q4K(args.dll)
    inventory = load_inventory(BF16, WORK / "inventory.json")

    def blocks():
        for i in range(LAYERS):
            check_free(writer.f.tell())
            promote = i in plan["promoted"]
            print(f"Layer {i:02} {'Q4_K' if promote else 'H64'}", flush=True)
            chunks = (quantizer.chunks(BF16, inventory, i) if promote else
                      h.layer_chunks(banks, i, hashes[str(i)]))
            sha = hashlib.sha256()
            for chunk in validate(chunks, EXPERTS, Q4_K if promote else H64):
                sha.update(chunk)
                yield chunk
            layer_hashes[str(i)] = sha.hexdigest()

    partial, writer = h.S.stage_pack(args.out)
    try:
        writer.add_bytes("experts.layout", table)
        if writer.add_chunks("experts", blocks()) != plan["routed_bytes"]:
            raise ValueError("Routed payload size mismatch")
        for key, (off, size, expected) in keep.items():
            check_free(writer.f.tell())
            writer.add_file(key, str(base), off, size)
            if writer.entries[-1][3] != expected:
                raise ValueError(f"Section {key} has changed")
        writer.add_bytes("meta", serialize())
        writer.close()
        if partial.stat().st_size != plan["file_bytes"]:
            raise ValueError("Final size differs from the preflight")
        saved = h.ModelFile(str(partial))
        if (saved.read("experts.layout") != table or saved.read("meta") != serialize()
                or not saved.verify("experts")):
            raise ValueError("Mixed pack failed readback")
        h.S.publish_pack(partial, args.out, force=False)
    finally:
        writer.f.close()
        partial.unlink(missing_ok=True)
    print(f"Verified {args.out}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ranking", type=Path, default=LAB / "ranking.json")
    cli.add_argument("--fork", type=Path, default=ROOT / "build/caldera-fast")
    cli.add_argument("--dll", type=Path, default=ROOT / "build/amd-fork/bin/ggml-base.dll")
    cli.add_argument("--random-seed", type=int, help="Random control instead of importance")
    cli.add_argument("--out", type=Path, help="Omit to report budgets without writing a pack")
    prepare(cli.parse_args())
