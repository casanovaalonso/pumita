"""CPU-only comparison with the pinned LookAtMyQuant source and local banks."""
from pathlib import Path
import sys
import subprocess
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LAMQ = ROOT / "build/lookatmyquant-audit"
PIN = "2de6663dd2d704337b6eecae820d210734825814"


def rtr(words, n, bits):
    # expert_body.glsl: address each window relative to the row end.
    p = words.shape[1]*32 - np.arange(1, n+1)*bits//4
    lo, shift = p//32, (p%32).astype("u4")
    padded = np.pad(words, ((0, 0), (0, 1)))
    return ((words[:, lo] >> shift) | (padded[:, lo+1] << (32-shift))) & 4095


def trellis(words):
    # engine_ldlq.comp: recover the five symbols before each lane.
    prev = np.roll(words, 1, axis=1) >> 22
    prev[:, ::4] = 0
    state = np.zeros_like(words)
    for k in range(5):
        state = (state << 2) | ((prev >> (2*k)) & 3)
    result = []
    for k in range(16):
        state = ((state << 2) | ((words >> (2*k)) & 3)) & 4095
        result.append(state.astype("u2"))
    return np.stack(result, axis=-1).reshape(-1, 64)


def main():
    if subprocess.check_output(["git", "-C", str(LAMQ), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Check upstream revision")
    sys.path[:0] = [str(LAMQ), str(ROOT / "tools")]
    from runtime_cuda.mistral5 import codecs
    from rtr28 import inventory, BITS
    torch.set_num_threads(2)
    for dim in (768, 4096):
        folder = ROOT / f"build/t4-verified/rotations/{dim}_0"
        for name, ref in zip(("A", "B", "signs"), codecs._factors(dim, 0, "cpu")):
            np.testing.assert_array_equal(np.fromfile(folder / f"{name}.f32.bin", "<f4"), ref.numpy().ravel())
        print("Exact rotation factors", dim)
    seen = set()
    for layer, bank, bits, size, _ in inventory():
        if bits in seen:
            continue
        rate = next(k for k, v in BITS.items() if v == bits)
        assert bank.stat().st_size == size
        stride = size//512
        assert stride == codecs.expert_bytes(rate=rate)
        with bank.open("rb") as f:
            f.seek(511*stride)
            raw = bytearray(f.read(stride))
        parts = list(codecs.batch_parts(torch.frombuffer(raw, dtype=torch.uint8).reshape(1,-1),768,4096,rate))
        for step, n in enumerate((768,4096)):
            m = 768*4096//n
            length = m*n*bits//32
            start = step*(length+8192)
            words = np.frombuffer(raw, "<u4", length//4, start).reshape(m,-1)
            scales = np.frombuffer(raw, "<f2", m, start+length)
            np.testing.assert_array_equal(scales, parts[2*step+1][0].numpy())
            ref = codecs.unpack_periodic_trellis_u32(parts[2*step][0], n, codecs.periodic_k_seq(rate))
            np.testing.assert_array_equal(rtr(words,n,bits),ref.numpy())
        print("Exact RTR indices and scales", rate, layer, stride)
        seen.add(bits)
    assert seen == set(BITS.values())
    path = ROOT / "results/runs/ldlq4096-x4-v1/layer7/experts.bin"
    with path.open("rb") as f:
        for idx in (0,511):
            f.seek(idx*1769472)
            for cols in (768,4096):
                raw = f.read(884736)
                words = np.frombuffer(raw,"<u4",196608).reshape(-1,cols//16)
                syms = ((words[:,:,None] >> np.arange(0,32,2,dtype="u4")) & 3).reshape(-1,64)
                windows = np.lib.stride_tricks.sliding_window_view(np.pad(syms,((0,0),(5,0))),6,axis=1)
                np.testing.assert_array_equal(trellis(words), windows @ [1024,256,64,16,4,1])
            print("Exact LDLQ indices",idx)


if __name__ == "__main__":
    with patch.object(torch.cuda, "is_available", return_value=False), torch.device("cpu"):
        main()
