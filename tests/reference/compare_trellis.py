"""P04 beam4 byte comparison. Only synthetic FFN rows, no model files."""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from trellis import LEVEL_HASH

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT)]
from evaluation.manifest import file_digest, write_once
from qwen3_trellis import encode, levels
from vk_engine import Device
from quant_amd.device import BANK_BYTES

WIDTHS = (4096, 12288)
SHADERS = ("engine_h64.spv", "trellis_encode.spv")


def weights(width):
    # Same dyadic BF16 values as tests/gguf_trellis.cpp::fixture.
    i = np.arange(2*width, dtype=np.int64)
    return ((i*73%251-125)/128).astype("<f4").reshape(2, width)


def fingerprints(build, exe, dll, table):
    data = dll.read_bytes()
    # nano_vulkan dispatches from the parent of its compiled MOE_SHADER.
    paths = set(re.findall(rb"(?:[a-zA-Z]:)?[/\\][^\x00\r\n:]*?[/\\]smoke\.spv\x00", data))
    if len(paths) != 1 or Path(paths.pop()[:-1].decode("utf-8")).parent.resolve() != build:
        raise ValueError("DLL shader directory differs from the declared build")
    binary = exe.read_bytes()
    if b"nano_vulkan.dll\0" not in binary.lower():
        raise ValueError("Expected the linked nano_vulkan test executable")
    raw = table.tobytes()
    if (table.dtype != "<f4" or table.shape != (4096,) or sha256(raw).hexdigest() != LEVEL_HASH
            or raw not in binary):
        raise ValueError("Expected the pinned Trellis2 FP32 table in both implementations")
    artifacts = {exe.name: sha256(binary).hexdigest(), dll.name: sha256(data).hexdigest()}
    for name in SHADERS:
        spv = (build/name).read_bytes()
        if not spv.startswith(b"\x03\x02\x23\x07"):
            raise ValueError("Invalid shader module")
        artifacts[name] = sha256(spv).hexdigest()
    sources = [Path(__file__), ROOT/"tests/gguf_trellis.cpp", ROOT/"src/quant/trellis_stream.hpp",
               ROOT/"tools/qwen3_trellis.py", ROOT/"tools/vk_engine.py", ROOT/"src/inference.cpp",
               *(ROOT/"shaders"/Path(s).with_suffix(".comp") for s in SHADERS)]
    return dict(artifacts=artifacts, sources={p.name: file_digest(p) for p in sources},
                table_fp32_sha256=LEVEL_HASH)


def native_output(exe, gpu):
    return subprocess.check_output([exe, "--gpu", gpu], text=True, encoding="ascii", timeout=120)


def python_output(dll, gpu, table):
    dev = Device([BANK_BYTES], gpu, False, dll=dll)
    try:
        # Refuse a different DLL already resident under the same module name.
        get_name = ctypes.windll.kernel32.GetModuleFileNameW
        get_name.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_name.restype = ctypes.c_uint32
        name = ctypes.create_unicode_buffer(32768)
        if (not 0 < get_name(dev.lib._handle, name, len(name)) < len(name)
                or Path(name.value).resolve() != dll):
            raise ValueError("Unexpected loaded Vulkan DLL")
        dev.up[:table.nbytes] = table.tobytes()
        dev.send(0, table.nbytes)
        dev.flush()
        np.testing.assert_array_equal(dev.read(0, 4096, "<u4"), table.view("<u4"))
        return {width: encode(dev, weights(width)).tobytes() for width in WIDTHS}
    finally:
        dev.close()


def compare(build, gpu):
    if not re.fullmatch("uuid:[0-9a-fA-F]{32}", gpu):
        raise ValueError("Expected an explicit GPU UUID")
    build = build.resolve(strict=True)
    exe = build/"Release/gguf_trellis_gpu.exe"
    dll = build/"Release/nano_vulkan.dll"
    table = levels()
    before = fingerprints(build, exe, dll, table)
    lines = native_output(exe, gpu).splitlines()
    if len(lines) != len(WIDTHS):
        raise ValueError("Incomplete or repeated native output")
    expected = python_output(dll, gpu, table)
    cohort = []
    for width, line in zip(WIDTHS, lines, strict=True):
        size = 2*width//64*18
        if not re.fullmatch(f"{width} [0-9a-f]{{{size*2}}}", line):
            raise ValueError(f"Unexpected native payload for width {width}")
        data = bytes.fromhex(line.split()[1])
        if len(expected[width]) != size:
            raise ValueError("Wrong historical byte count")
        if data != expected[width]:
            first = next(i for i, (a, b) in enumerate(zip(data, expected[width])) if a != b)
            raise ValueError(f"Width {width}, first mismatch at byte {first}")
        bf16 = (weights(width).view("<u4") >> 16).astype("<u2")
        cohort.append(dict(rows=2, cols=width, blocks=2*width//64, bytes=size,
                           bf16_sha256=sha256(bf16.tobytes()).hexdigest(),
                           native_sha256=sha256(data).hexdigest(),
                           python_sha256=sha256(expected[width]).hexdigest()))
    if before != fingerprints(build, exe, dll, levels()):
        raise ValueError("Sources, DLL, executable, shaders or LUT changed during comparison")
    return dict(schema="p04-trellis-beam4-v1", gpu=gpu, cohort=cohort, synthetic=True,
                bytes_compared=sum(r["bytes"] for r in cohort), mismatches=0, **before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        raise FileExistsError(args.out)
    report = compare(args.build, args.gpu)
    if args.out is not None:
        print("report_sha256", write_once(args.out, report))
    else:
        print(json.dumps(report, sort_keys=True))
