"""Estimate expert-only rate budgets from GGUF tensor sizes, including fixed file overhead."""
import argparse
import json
import math
from pathlib import Path
import sys
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/"llama.cpp/gguf-py"))
import gguf


def plan(path, gib, reserve, rates):
    if not (math.isfinite(gib) and 0 <= reserve < gib):
        raise ValueError("Invalid budget")
    reader = gguf.GGUFReader(path)
    experts = [t for t in reader.tensors if re.fullmatch(r"blk\.\d+\.ffn_(?:gate|up|down|gate_up)_exps\.weight", t.name)]
    if not experts:
        raise ValueError("No routed expert matrices")
    n = sum(int(t.n_elements) for t in experts)
    fixed = path.stat().st_size - sum(int(t.n_bytes) for t in experts)
    usable = int((gib-reserve)*2**30)
    sizes = {}
    for rate in sorted(set(rates)):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid rate")
        sizes[rate] = fixed + sum(math.ceil(int(t.n_elements)*rate/8) for t in experts)
    return dict(model=path.name, file_bytes=path.stat().st_size, expert_weights=n,
                expert_matrices=len(experts), fixed_bytes=fixed, budget_gib=gib, reserve_gib=reserve,
                ceiling_bpw=8*(usable-fixed)/n, projected_gib={k:v/2**30 for k,v in sizes.items()},
                highest_fitting_bpw=max((r for r,size in sizes.items() if size <= usable), default=None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--gib",type=float,default=32)
    p.add_argument("--reserve",type=float,default=4,help="GiB excluded for runtime and OS")
    p.add_argument("--rates",type=float,nargs="+",default=[2.25,3.375,3.5,4,4.5])
    args = p.parse_args()
    print(json.dumps([plan(m,args.gib,args.reserve,args.rates) for m in args.models],indent=2))
