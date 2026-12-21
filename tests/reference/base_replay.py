"""Replay only the 102 P04 Trellis2 matrices, with bounded BF16 reads."""
import argparse
from collections import Counter
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import base_package
import compare_trellis
from evaluation.manifest import file_digest, write_once
from evaluation.paired_windows import _hold_candidates
from qwen3_trellis import LLAMA_SOURCE, encode, gguf, levels
from vk_engine import Device
from quant_amd.device import BANK_BYTES

TYPE = gguf.GGMLQuantizationType
TILE = 4 << 20  # Same number of FP32 elements per submission as the Python encoder.


def reader_pins():
    lock = json.loads((ROOT/"deps/sources.lock.json").read_bytes())["files"]
    # Extra LF-normalized reader pins at the same fork revision as P01.
    required = {"gguf-py/gguf/gguf_reader.py": "13065e301a6067115b8e866a9e8f3c5b444214ca8ad3bc1f04f7a6938160eeab",
                "gguf-py/gguf/quants.py": "466a8e7219b00bf9744fa09d34072aafe36174f6a22a0f3b9b80d9ae3618c133"}
    for key in ("gguf-py/gguf/__init__.py", "gguf-py/gguf/constants.py", "ggml/src/trellis2-table.inc"):
        required[key] = lock["llama"][key]
    for key in ("tools/qwen3_trellis.py", "tools/vk_engine.py"):
        required[key] = lock["project"][key]
    for name, pin in required.items():
        path = (ROOT if name.startswith("tools/") else LLAMA_SOURCE)/name
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != pin:
            raise ValueError(f"Unpinned source {path.name}")
    if (TYPE.TRELLIS2.value != 142 or gguf.GGML_QUANT_SIZES[TYPE.TRELLIS2] != (64, 18)
            or gguf.GGML_QUANT_SIZES[TYPE.BF16] != (1, 2)):
        raise ValueError("Unexpected reader ABI")
    return {Path(k).name: v for k, v in required.items()}


def directory(reader, size, *, base):
    """Retain metadata only. No tensor views escape the GGUF reader."""
    expected = ({TYPE.TRELLIS2: 102, TYPE.Q4_0: 6, TYPE.Q8_0: 146, TYPE.F32: 145}
                if base else {TYPE.BF16: 254, TYPE.F32: 145})
    by_name = {t.name: t for t in reader.tensors}
    if (reader.fields["general.architecture"].contents() != "qwen3" or len(by_name) != 399
            or Counter(t.tensor_type for t in reader.tensors) != expected):
        raise ValueError("Unexpected Qwen3 tensor inventory")
    fixed = set(base_package._reference()["fixed_q4_0"])
    records, spans = {}, []
    for layer in range(36):
        for p in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{p}.weight"
            t = by_name.get(name)
            rows, cols = (4096, 12288) if p == "down" else (12288, 4096)
            kind, width = TYPE.BF16, cols*2
            if base:
                kind, width = ((TYPE.Q4_0, cols//32*18) if name in fixed
                               else (TYPE.TRELLIS2, cols//64*18))
            if (t is None or t.tensor_type != kind or tuple(t.shape) != (cols, rows)
                    or t.n_elements != rows*cols or t.n_bytes != rows*width
                    or t.data.dtype != np.uint8 or t.data.shape != (rows, width)
                    or t.data.nbytes != rows*width or not 0 <= t.data_offset <= size-t.n_bytes):
                raise ValueError(f"Invalid GGUF matrix {name}")
            start = int(t.data_offset)
            spans.append((start, start+int(t.n_bytes)))
            if name not in fixed:
                records[name] = (rows, cols, start)
    spans.sort()
    if len(records) != 102 or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Missing or overlapping FFN matrices")
    return records


def matrix(source, target, device, name, rows, cols):
    """Decode BF16 bits exactly, releasing the current tile before the next."""
    bf, base, replay = sha256(), sha256(), sha256()
    step = TILE//cols
    width = cols//64*18
    for start in range(0, rows, step):
        n = min(step, rows-start)
        raw = source.read(n*cols*2)
        expected = target.read(n*width)
        if len(raw) != n*cols*2 or len(expected) != n*width:
            raise ValueError(f"Short GGUF read for {name}")
        x = np.frombuffer(raw, "<u2").reshape(n, cols).astype("<u4")
        x <<= 16
        fp = x.view("<f4")
        if not np.isfinite(fp).all():
            raise ValueError(f"Nonfinite BF16 in {name}")
        encoded = encode(device, fp)
        if encoded.dtype != np.uint8 or encoded.shape != (n, width):
            raise ValueError("Historical encoder returned an invalid layout")
        if encoded.tobytes() != expected:
            mismatch = np.argmax(encoded.ravel() != np.frombuffer(expected, "u1"))
            raise ValueError(f"{name} first mismatch at byte {start*width+int(mismatch)}")
        bf.update(raw)
        replay.update(encoded)
        base.update(expected)
        del x, fp, raw, expected, encoded
    return dict(name=name, rows=rows, cols=cols, bytes=rows*width, blocks=rows*cols//64,
                bf16_sha256=bf.hexdigest(), base_sha256=base.hexdigest(), python_sha256=replay.hexdigest())


def fingerprints(build, dll, report):
    info = compare_trellis.fingerprints(build, dll.with_name("gguf_trellis_gpu.exe"), dll, levels())
    for module, key in zip(compare_trellis.SHADERS, ("h64_sha256", "beam_sha256"), strict=True):
        if info["artifacts"][module] != report[key]:
            raise ValueError(f"Shader differs from conversion: {module}")
    if info["table_fp32_sha256"] != report["table_sha256"]:
        raise ValueError("Lookup table differs from conversion")
    for path in (Path(__file__), Path(base_package.__file__)):
        info["sources"][path.name] = file_digest(path)
    return dict(**info, pinned_lf_sha256=reader_pins())


def initialize(dev, dll, report):
    get_name = ctypes.windll.kernel32.GetModuleFileNameW
    get_name.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_name.restype = ctypes.c_uint32
    name = ctypes.create_unicode_buffer(32768)
    if not 0 < get_name(dev.lib._handle, name, len(name)) < len(name) or Path(name.value).resolve() != dll:
        raise ValueError("Unexpected loaded DLL")
    table = levels()
    if sha256(table.tobytes()).hexdigest() != report["table_sha256"]:
        raise ValueError("Changed lookup table")
    dev.up[:table.nbytes] = table.tobytes()
    dev.send(0, table.nbytes)
    dev.flush()
    np.testing.assert_array_equal(dev.read(0, 4096, "<u4"), table.view("<u4"))


def run(package, report_sha256, teacher, build, out):
    if out.exists():
        raise FileExistsError(out)
    with (base_package.open_package(package, report_sha256) as (model, report),
          _hold_candidates({"bf16": teacher}) as locked):
        bf16 = locked["bf16"]
        if file_digest(bf16) != report["input_sha256"]:
            raise ValueError("Wrong BF16 input")
        build = build.resolve(strict=True)
        dll = build/"Release/nano_vulkan.dll"
        info = fingerprints(build, dll, report)
        inputs = directory(gguf.GGUFReader(bf16), bf16.stat().st_size, base=False)
        outputs = directory(gguf.GGUFReader(model), model.stat().st_size, base=True)
        if inputs.keys() != outputs.keys():
            raise ValueError("Mismatched FFN directories")
        gpu = "uuid:"+report["gpu_uuid"]
        records = []
        dev = Device([BANK_BYTES], gpu, False, dll=dll)
        try:
            initialize(dev, dll, report)
            with bf16.open("rb") as source, model.open("rb") as target:
                for name, (rows, cols, start) in inputs.items():
                    source.seek(start)
                    target.seek(outputs[name][2])
                    records.append(matrix(source, target, dev, name, rows, cols))
                    print(f"{len(records)}/102 {name}", flush=True)
        finally:
            dev.close()
        if info != fingerprints(build, dll, report):
            raise ValueError("Encoder, reader or binary changed during replay")
        total = sum(row["bytes"] for row in records)
        if len(records) != 102 or total != 102*4096*12288//64*18:
            raise ValueError("Incomplete replay")
        result = dict(schema="p04-base-replay-v1", gpu=gpu, matrices=records, count=len(records),
                      tile_elements=TILE, bytes_compared=total, mismatches=0,
                      report_sha256=report_sha256, bf16_sha256=report["input_sha256"],
                      model_sha256=report["model_sha256"], **info)
        return write_once(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "teacher", "build", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    print("replay_sha256", run(**vars(parser.parse_args())))
