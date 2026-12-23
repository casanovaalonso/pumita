"""Recompute the Ember prefix and consume routed moments before host verification."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter as clock

from ember_prefixes import BLOCKS, capture, torch
from ember_multi import ROOT, levels
from hip_resident import hashes, torch_resident


def run(dll):
    refs = json.loads(Path("results/trellis-amd/ember-multi.json").read_bytes())
    report = dict(torch=torch.__version__, hip=torch.version.hip, dll=sha256(dll.read_bytes()).hexdigest())
    table = levels()
    pending = []

    def consume(block, tensors):
        pending.append(tensors)
        if block != BLOCKS[-1]:
            return
        counts = torch.cat([t["counts"] for t in pending])
        for key, depth in (("first",3), ("last",3)):
            raw = torch.cat([t[key] for t in pending])
            def rows(t):
                w = torch.cat((t["gate"], t["up"]), dim=2) if key == "first" else t["down"]
                return w.transpose(1,2)
            weights = torch.cat([rows(t) for t in pending]).contiguous()
            torch.cuda.current_stream().synchronize()
            start = clock()
            with torch_resident(dll, raw, counts, weights, table) as bank:
                setup = (clock()-start)*1000
                with bank.schedule(16, depth) as replay:
                    packed, lower = replay(True)
                    digests = {}
                    for i, index in enumerate(BLOCKS):
                        sl = slice(32*i,32*(i+1))
                        result = list(hashes(packed[sl],lower[sl]))
                        if result != refs[str(index)][key]["reference"]:
                            raise ValueError(f"Device path mismatch for block {index}/{key}: {result}")
                        digests[index] = result
                    report[key] = dict(bank_setup_ms=setup, streams=depth, hashes=digests)
                    del packed, lower
            del raw, weights

    stats = capture(consume, deterministic=True)
    if stats != {b: refs[str(b)]["stats"] for b in BLOCKS}:
        raise ValueError(f"Prefix statistics changed: {stats}")
    report["stats"] = stats
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=ROOT/"torch/trellis_tiled.dll")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
