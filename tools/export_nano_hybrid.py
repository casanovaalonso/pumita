"""Build a text-only NemoChonk GGUF with verified Trellis2 expert overrides."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT.parent / "llama.cpp"
sys.path[:0] = [str(FORK), str(FORK/"gguf-py")]
import gguf
import torch
from conversion.nemochonk import NemoChonkModel
from export_trellis_amd import MOE_BLOCKS, sha

Q = gguf.GGMLQuantizationType


def overlays(folder):
    tensors = {}
    for entry in json.loads((folder/"trellis2-index.json").read_bytes()):
        bid = MOE_BLOCKS[entry["layer"]]
        path = folder / entry["file"]
        if bid != entry["block"] or sha(path) != entry["sha256"]:
            raise ValueError(f"Bad bank {path}")
        reader = gguf.GGUFReader(path)
        expected = {f"blk.{bid}.ffn_{name}_exps.weight": shape for name, shape in
                    (("up", (768,4096,512)), ("down", (4096,768,512)))}
        if {t.name for t in reader.tensors} != set(expected):
            raise ValueError(f"Missing projection {path}")
        for t in reader.tensors:
            if t.name in tensors or tuple(t.shape) != expected[t.name] or t.tensor_type != Q.TRELLIS2:
                raise ValueError(t.name)
            tensors[t.name] = t.data
    if not tensors:
        raise ValueError("No complete banks")
    return tensors


class HybridNano(NemoChonkModel):
    model_arch = gguf.MODEL_ARCH.NEMOCHONK
    no_mtp = True

    def prepare_tensors(self):
        original = self.gguf_writer.add_tensor
        remaining = self.overrides.copy()

        def inject(name, tensor, *args, **kwargs):
            if name in remaining:
                if kwargs.get("raw_dtype") != Q.MXFP4:
                    raise ValueError(f"Unexpected original type for {name}")
                return original(name, remaining.pop(name), raw_dtype=Q.TRELLIS2)
            return original(name, tensor, *args, **kwargs)

        self.gguf_writer.add_tensor = inject
        try:
            super().prepare_tensors()
        finally:
            self.gguf_writer.add_tensor = original
        if remaining:
            raise ValueError(f"Unmatched expert tensors: {list(remaining)}")


def verify(path, overrides):
    reader = gguf.GGUFReader(path)
    tensors = {t.name:t for t in reader.tensors}
    for bid in MOE_BLOCKS.values():
        for name in ("up","down"):
            key = f"blk.{bid}.ffn_{name}_exps.weight"
            t = tensors[key]
            if t.tensor_type != (Q.TRELLIS2 if key in overrides else Q.MXFP4):
                raise ValueError(key)
            if key in overrides:
                import numpy as np
                if not np.array_equal(overrides[key], t.data):
                    raise ValueError(f"Changed bytes: {key}")
    print("Validated",len(tensors),"tensors,",len(overrides)//2,"Trellis2 layers,",path.stat().st_size,"bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path.home()/"Documents/models/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--banks",type=Path,default=ROOT/"build/trellis2-amd")
    parser.add_argument("--output",type=Path,default=ROOT/"build/Nano-Trellis2-MXFP4.gguf")
    args = parser.parse_args()
    tensors = overlays(args.banks)
    print("Trellis2:", sorted(tensors))
    if args.output.exists():
        verify(args.output, tensors)
        return
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp, torch.inference_mode():
        path = Path(tmp)/args.output.name
        model = HybridNano(args.model, gguf.LlamaFileType.MOSTLY_BF16, path)
        model.overrides = tensors
        model.write()
        verify(path, tensors)
        path.rename(args.output)


if __name__ == "__main__":
    main()

