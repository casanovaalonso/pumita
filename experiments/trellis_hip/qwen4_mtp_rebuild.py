"""Rebuild only Qwen4 MTP tensors from the pinned BF16 checkpoint."""
import argparse
import hashlib
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
import sys

from qwen4_mtp_replay import REBUILT
from serve_qwen_h64 import D275, DIGESTS, MODEL, verify_digest

SOURCE = "5d07c9c13ad9c9972ca0d00916af6679b40fe62940a006a0dee036dae9eec43f"
DENSE = "23fdc4781bdb3547d81498ec293e2bdef9a70faf70efb41a0774d60b156f3be2"
Q2 = "6b8dae3e347b57abb63917562ae4262d826c4974b9879c8612ea9075f3728c8b"
MANIFEST = Path(__file__).with_name("qwen4_mtp_sources.json")


def checkpoint(caldera, folder):
    tools = caldera.resolve(strict=True) / "tools"
    sys.path[:0] = [str(tools / "convert"), str(tools)]
    import checkpoint as ck
    manifest = json.loads(MANIFEST.read_text())
    verify_digest(folder / "config.json", "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba")
    for name, info in manifest["sources"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() not in (info["etag"], info["compact"]):
                raise ValueError(f"Unexpected checkpoint shard {name}")
    source = ck.Checkpoint(folder)
    hc = ck.HcFp8(source, draft_only=True)
    mtp = ck.CheckpointMtp(source, {k[4:] for k in hc.entries})
    if len(hc.entries) != 6 or len(mtp.names) != 23 or mtp.source_sha256() != SOURCE:
        raise ValueError("Expected the pinned 31 MTP tensors")
    return source, mtp, hc, manifest


def rebuild(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    verify_digest(args.model, DIGESTS[D275 if args.pack == D275 else MODEL])
    _, mtp, hc, manifest = checkpoint(args.caldera, args.checkpoint)
    import model_sections as sections
    from model_file import ModelFile
    base = ModelFile(str(args.model))
    meta = json.loads(base.read("meta"))
    dense = b"".join(mtp.dense_chunks())
    if mtp.dense_index() != base.read("mtp/dense.index") or hashlib.sha256(dense).hexdigest() != DENSE:
        raise ValueError("MTP dense weights or layout differ")
    offset = base.section("hc_fp8")[1] - hc.total
    fp8 = {k: v for k, v in meta["hc_fp8"]["tensors"].items() if k.startswith("mtp.")}
    if offset < 0 or fp8 != {k: dict(v, codes=v["codes"] + offset, scales=v["scales"] + offset)
                             for k, v in hc.entries.items()}:
        raise ValueError("The MTP matrices must be the final six FP8 matrices")
    with ThreadPool(4) as pool:
        mix = b"".join(hc.chunks(pool))
        experts = b"".join(mtp.expert_chunks(pool))
    if len(mix) != hc.total or hashlib.sha256(experts).hexdigest() != Q2:
        raise ValueError("Unexpected MTP expert bytes or FP8 length")
    meta["mtp"].update(source_sha256=SOURCE, revision=manifest["revision"],
                       repository="Qwen/Qwen4-35B-A3B", source_files=manifest["sources"])
    replacements = {"mtp/dense": dense, "mtp/experts": experts,
                    "hc_fp8": base.read("hc_fp8")[:offset] + mix,
                    "meta": json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()}
    partial, writer = sections.stage_pack(args.out)
    try:
        for name in base.names():
            start, size = base.section(name)
            if name in replacements:
                writer.add_bytes(name, replacements[name])
            else:
                writer.add_file(name, str(args.model), start, size)
                if writer.entries[-1][3] != base.sections[name][2]:
                    raise ValueError(f"Unexpected change in {name}")
            if name != "meta" and writer.entries[-1][1:3] != (start, size):
                raise ValueError(f"Section moved: {name}")
        writer.close()
        verify_digest(partial, REBUILT[args.pack])
        sections.publish_pack(partial, args.out, False)
    finally:
        writer.f.close()
        partial.unlink(missing_ok=True)
    print(REBUILT[args.pack], args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=REBUILT, required=True)
    for name in ("model", "caldera", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    rebuild(parser.parse_args())
