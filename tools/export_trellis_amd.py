"""Export complete expert banks, one GGUF per verified checkpoint layer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "llama.cpp/gguf-py"))
import gguf
from ldlq_gguf import MOE_BLOCKS, add_experts, open_bank


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(run, output):
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((run / "progress.json").read_bytes())
    if not records or len({r["layer"] for r in records}) != len(records):
        raise ValueError("Invalid progress")
    index = []
    for r in records:
        layer = r["layer"]
        bid = MOE_BLOCKS[layer]
        folder = run / f"layer{layer}"
        manifest = folder / "manifest.json"
        if sha(manifest) != r["manifest"]:
            raise ValueError(f"Bad manifest {layer}")
        meta = json.loads(manifest.read_bytes())
        if meta["bank"] != r["sha256"] or meta["identity"] != r["identity"]:
            raise ValueError(f"Bad bank identity {layer}")
        bank = open_bank(folder)
        path = output / f"experts-blk{bid}-{r['sha256'][:12]}.gguf"
        with tempfile.TemporaryDirectory(dir=output) as temp:
            tmp = Path(temp) / path.name
            writer = gguf.GGUFWriter(tmp, "nemochonk")
            writer.add_string("trellis2.bank_sha256", r["sha256"])
            writer.add_uint32("trellis2.checkpoint_layer", layer)
            add_experts(writer, layer, bank)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            del writer
            digest = sha(tmp)
            if path.exists():
                if sha(path) != digest:
                    raise ValueError(f"Conflicting export {path}")
            else:
                tmp.rename(path)
        index.append(dict(layer=layer, block=bid, file=path.name, sha256=digest, source=r["sha256"]))
        print(layer, bid, path.name, path.stat().st_size, flush=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        tmp = Path(temp) / "trellis2-index.json"
        tmp.write_text(json.dumps(index, indent=2))
        tmp.replace(output / tmp.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/runs/ldlq4096-x4-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "build/trellis2-amd")
    args = parser.parse_args()
    export(args.run, args.output)
