"""Check algebraic equivalence for Nano 32GB expert 0 on CPU."""
import hashlib
import io
import sys
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from runtime_cuda.mistral5.codecs import (
    batch_parts, decode_batch, rotate, unpack_periodic_trellis_u32,
)

URL = ("https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB/"
       "resolve/77a3aa6bf6e845567c03c86bc7cb4ae9aa500fee/")
with urllib.request.urlopen(URL + "codebooks.pt", timeout=60) as response:
    table = torch.load(io.BytesIO(response.read()), map_location="cpu",
                       weights_only=True)["rtr2"].float()
request = urllib.request.Request(URL + "experts_layer_05.bin",
                                 headers={"Range": "bytes=0-1582591"})
with urllib.request.urlopen(request, timeout=60) as response:
    if response.status != 206 or response.headers["Content-Range"] != "bytes 0-1582591/810287104":
        raise RuntimeError("Incorrect HTTP range")
    data = response.read()
if hashlib.sha256(data).hexdigest() != "0b0bac196432f6ddce11a0561708eae48f7c39682975b0fe1a37c70af4afb00e":
    raise ValueError("Unexpected record")
records = torch.frombuffer(bytearray(data), dtype=torch.uint8)[None]
parts = iter(batch_parts(records, 768, 4096, "rtr2"))
torch.manual_seed(42)
for matrix in decode_batch(records, 768, 4096, "rtr2", table=table):
    n = matrix.shape[-1]
    x = torch.randn(1, n)
    expected = matrix[0] @ x[0]
    words = next(parts)[0].long() & 0xffffffff
    shifts = 2 * torch.arange(n - 1, -1, -1)
    i, s = shifts // 32, shifts % 32
    padded = torch.nn.functional.pad(words, (0, 1))
    indices = ((words[:, i] >> s) | (padded[:, i+1] << (32-s))) & 4095
    torch.testing.assert_close(indices, unpack_periodic_trellis_u32(words.int(), n, (2,)))
    actual = (table[indices] @ rotate(x)[0]) * next(parts)[0].float()
    error = ((expected - actual).norm() / expected.norm()).item()
    print(f"n={n} relative_L2={error:.8g}")
    if not error < 1e-5:
        raise ArithmeticError("Excessive error")
