"""Audit measured Vulkan selections against the local checkpoint and Tekken."""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from safetensors import safe_open
import torch
from capture_text import MODEL, LAMQ, OUT, SOURCES, sha
from report_reuse import read


def main():
    sys.path.insert(0,str(LAMQ))
    from runtime_mlx.mistral5.tokenizer import Tekken
    from runtime_cuda.mistral5.arch import routing
    torch.set_num_threads(4)
    tok = Tekken(MODEL)
    info = json.loads((OUT/"manifest.json").read_bytes())
    index = json.loads((MODEL/"consolidated.safetensors.index.json").read_bytes())["weight_map"]
    if info["tokenizer_sha256"] != sha(MODEL/"tekken.json") or len(info["docs"]) != len(SOURCES):
        raise ValueError("Unexpected corpus or tokenizer")
    for layer in (5,7):
        rows = read(layer)
        def original(suffix):
            key = f"layers.{layer}.{suffix}"
            with safe_open(MODEL/index[key],framework="pt") as f:
                tensor = f.get_tensor(key)
            if tensor.view(torch.uint8).numpy().tobytes() != Path(f"data/l{layer}",key).read_bytes():
                raise ValueError(f"{key} differs from checkpoint")
            return tensor.float()
        gate,bias = original("gate.weight"),original("router_biases")
        changed_order = changed_set = transitions = observed = 0
        random_sum = 0.
        for d,meta in enumerate(info["docs"]):
            folder = OUT/str(d)
            for name,digest in meta["files"].items():
                if sha(folder/name) != digest:
                    raise ValueError(f"Bad capture {d}/{name}")
            tokens = np.fromfile(folder/"tokens.i32",dtype="<i4").tolist()
            text = Path(SOURCES[d]).read_text(encoding="utf-8-sig")
            excerpt = b"".join(tok.vocab[i-tok.offset] for i in tokens[1:])
            if (not text.encode().startswith(excerpt) or meta["source"] != SOURCES[d]
                    or hashlib.sha256(excerpt).hexdigest()!=meta["text_sha256"]
                    or tokens != [tok.bos,*tok.encode(excerpt.decode())] or len(tokens)!=385):
                raise ValueError(f"Token source mismatch {d}")
            x = torch.from_numpy(np.fromfile(folder/f"l{layer}.shortcut.f32",dtype="<f4").reshape(-1,3072))
            logits = torch.nn.functional.linear(x,gate)
            ids,_ = routing(logits,bias,10,3.16)
            freq = Counter()
            prev = None
            for pos,oracle in enumerate(ids.tolist()):
                row = rows[d,pos,1,"natural"]
                if row["token"] != tokens[pos]:
                    raise ValueError("Replay token mismatch")
                selected = row["ids"]
                if tuple(oracle) != selected:
                    changed_order += 1
                    changed_set += set(oracle) != set(selected)
                    scores = logits[pos].sigmoid()+bias
                    if any((scores[a]-scores[b]).abs() > 1e-5 for a,b in zip(oracle,selected)):
                        raise ValueError(f"Significant mismatch {layer}/{d}/{pos}")
                    print("Near tie",layer,d,pos,oracle,selected)
                # Compare with an exact random permutation expectation, excluding BOS.
                if pos:
                    freq.update(selected)
                    if prev is not None:
                        transitions += 1
                        observed += len(prev.intersection(selected))
                    prev = set(selected)
            random_sum += sum(n*(n-1) for n in freq.values())/(len(tokens)-1)
        print(layer,"CPU order mismatches",changed_order,"set mismatches",changed_set,
              "adjacent without BOS",observed/transitions,"random order expected",random_sum/transitions)


if __name__=="__main__":
    main()
