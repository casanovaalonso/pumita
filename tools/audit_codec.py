"""Check Vulkan readback against the pinned LookAtMyQuant implementation offline."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
REVISION = "2de6663dd2d704337b6eecae820d210734825814"



def verify_file(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected {expected}, got {actual}")


def compare(stream, expected, label):
    n = expected.numel() * 4
    actual = stream.read(n)
    if len(actual) != n:
        raise ValueError(f"{label}: expected {n} bytes, got {len(actual)}")
    got = torch.frombuffer(bytearray(actual), dtype=torch.int32).reshape(expected.shape)
    torch.testing.assert_close(got, expected.contiguous().view(torch.int32), rtol=0, atol=0,
                               msg=lambda detail: f"{label}: {detail}")


def check_truncated_bank(command, directory, stride, data, bank, table_file):
    """A missing final byte must be detected before even selecting a GPU."""
    (directory / "codebooks").mkdir()
    shutil.copyfile(data / table_file, directory / table_file)
    with (directory / bank.name).open("wb") as stream:
        stream.truncate(512 * stride - 1)
    test = subprocess.run([*command, directory], capture_output=True, text=True, timeout=30)
    if (test.returncode != 1 or "truncated RTR2 record 511" not in test.stderr
            or "selected=" in test.stdout):
        raise AssertionError(f"Incorrect truncated bank handling: {test}")
    print("Record 511 short by one byte: rejected before GPU selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamq", type=Path, default=Path(tempfile.gettempdir()) / "lamq-audit")
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--config", choices=("Release", "Debug"), default="Release")
    parser.add_argument("--device", default="AMD Radeon RX 9070 XT")
    parser.add_argument("--layer", type=int, choices=(5, 7), default=5)
    args = parser.parse_args()
    data = ROOT / f"data/l{args.layer}"
    rate = "rtr2p25" if args.layer == 7 else "rtr2"
    suffix = "7" if args.layer == 7 else ""
    table_file = f"codebooks/{rate}.f16.bin"
    git = ["git", "-C", str(args.lamq)]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION
            or subprocess.check_output([*git, "status", "--porcelain", "--", "runtime_cuda", "runtime_mlx"])):
        raise ValueError(f"Expected clean runtime_cuda at {REVISION}")
    sys.path.insert(0, str(args.lamq.resolve()))
    from runtime_cuda.mistral5 import codecs
    if Path(codecs.__file__).resolve() != (args.lamq / "runtime_cuda/mistral5/codecs.py").resolve():
        raise ValueError(f"Unexpected codecs module: {codecs.__file__}")
    bank = data / f"experts_layer_{args.layer:02d}.bin"
    verify_file(bank, "027050c207c096a2a97ea7842baf949ab84334a7bad521cfcfe4beadcf8db79f"
                if args.layer == 7 else "5a97d67807d3fa86d70afb7f54b3310da0fef6dcff7c449a82965c276058491d")
    verify_file(data / "codebooks.pt", "a9bc79e78e4ecbb828de43b67a2a8162ad11d1b573621d2c5ddc056cfdd1372f")
    verify_file(data / table_file, "a4d810349624e91043c122b622de8155baa6b96b10817ae0a71ada66c5da72d0")
    table = torch.load(data / "codebooks.pt", weights_only=True, map_location="cpu")[rate].float()
    stride = codecs.expert_bytes(768, 4096, rate)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "audit"
        exe = args.build / args.config / (f"codec{suffix}.exe" if os.name == "nt" else f"codec{suffix}")
        command = [exe.resolve(), args.device, args.build / f"debug_indices{suffix}.spv"]
        check_truncated_bank(command, Path(tmp), stride, data, bank, table_file)
        subprocess.run([*command, data, output], check=True, timeout=180)
        with bank.open("rb") as source, (output / "results.bin").open("rb") as stream:
            for expert in (0, 256, 511):
                source.seek(expert * stride)
                raw = torch.frombuffer(bytearray(source.read(stride)), dtype=torch.uint8)[None]
                parts = iter(codecs.batch_parts(raw, 768, 4096, rate))
                for matrix, cols in (("W1", 768), ("W2", 4096)):
                    codes, scales = next(parts)[0], next(parts)[0]
                    ids = codecs.unpack_periodic_trellis_u32(codes, cols, codecs.periodic_k_seq(rate))
                    weights = table[ids] * scales.float()[:, None]
                    name = f"expert {expert} {matrix}"
                    compare(stream, ids.int(), name + " indices")
                    compare(stream, weights, name + " weights")
                    print(f"{name}: {ids.numel()} indices and FP32 products bit-exact")
            if stream.read(1):
                raise ValueError("unexpected trailing data")


if __name__ == "__main__":
    main()
