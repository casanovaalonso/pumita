"""Convert feed-forward weights in one GGUF to the fork's Trellis2 format."""
import argparse
from contextlib import closing
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
if (ROOT / "build/reader/gguf-py").is_dir():
    os.environ.setdefault("QWEN_LLAMA_SOURCE", str(ROOT / "build/reader"))

try:
    import numpy as np
    from qwen3_trellis import LLAMA_SOURCE, gguf, init_device, levels
except ImportError as exc:
    raise SystemExit(f"{exc}\nRun scripts/setup_gguf.py first (see README.md).") from exc
from quant_amd.gguf_encoder import encode, prepare_gram

TYPE = gguf.GGMLQuantizationType
FFN = re.compile(r"blk\.\d+\.ffn_(gate_up|gate|up|down)(_exps|_shexp)?\.weight")


def select(reader):
    arch = reader.fields["general.architecture"].contents()
    if arch not in {"granite", "granitemoe", "llama", "mistral3", "qwen2", "qwen3",
                    "qwen3moe", "qwen4exp", "nemochonk"}:
        raise ValueError(f"Unsupported architecture {arch}")
    if reader.endianess != gguf.GGUFEndian.LITTLE or "split.count" in reader.fields:
        raise ValueError("Expected one unsplit little-endian GGUF")
    targets = {}
    for t in reader.tensors:
        if not FFN.fullmatch(t.name) or t.tensor_type == TYPE.TRELLIS2:
            continue
        if t.tensor_type not in (TYPE.F32, TYPE.F16, TYPE.BF16, TYPE.Q8_0, TYPE.MXFP4,
                                 TYPE.Q4_K, TYPE.Q6_K):
            raise ValueError(f"Unsupported input {t.name} ({t.tensor_type.name})")
        cols = int(t.shape[0])
        # llama-quantize can serialize trailing singleton dimensions.
        if len(t.shape) < 2 or any(dim != 1 for dim in t.shape[3:]) or cols % 64:
            raise ValueError(f"Unsupported shape for {t.name}: {t.shape}")
        targets[t.name] = (*t.data.shape[:-1], cols // 64 * 18)
    if not targets:
        raise ValueError("No eligible FFN weights found")
    return targets


def pack(device, table, t, shape, activations):
    cols = int(t.shape[0])
    factor = None
    if callable(activations):
        gram = activations(t.name, cols)
        if gram is not None:
            factor = prepare_gram(gram)
    elif activations:
        from quant_amd.gguf_calibration import projection_moment
        factor = prepare_gram(projection_moment(activations, t.name, cols))
    # Flatten experts into rows without mixing their input channels.
    rows = t.data.reshape(-1, t.data.shape[-1])
    packed = np.empty(shape, dtype=np.uint8).reshape(len(rows), -1)
    step = max(1, (16 << 20) // cols)
    for i in range(0, len(rows), step):
        weights = gguf.dequantize(rows[i:i + step], t.tensor_type)
        packed[i:i + step] = encode(device, weights, table, factor)
    return packed.reshape(shape)


def write(reader, targets, path, activations, dll):
    writer = gguf.GGUFWriter(path, reader.fields["general.architecture"].contents())
    writer.data_alignment = reader.alignment
    with closing(writer):
        for key, field in reader.fields.items():
            if key.startswith("GGUF.") or key in ("general.architecture", "general.file_type",
                                                   "trellis.encoder"):
                continue
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), field.types[0], sub_type=subtype)
        writer.add_string("trellis.encoder", "h64-beam4-ldlq" if activations else "h64-beam4-weight-only")
        for t in reader.tensors:
            if t.name in targets:
                shape = targets[t.name]
                writer.add_tensor_info(t.name, shape, np.dtype("u1"), math.prod(shape), TYPE.TRELLIS2)
            else:
                writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        table = levels()
        with closing(init_device(dll=dll)) as device:
            done = 0
            for t in reader.tensors:
                if t.name in targets:
                    writer.write_tensor_data(pack(device, table, t, targets[t.name], activations))
                    done += 1
                    print(f"[{done}/{len(targets)}] {t.name}", flush=True)
                else:
                    writer.write_tensor_data(t.data)


def native(target, filename, *options):
    # CMake also tracks shader inputs that can change without relinking the DLL.
    build = ROOT / "build" / target
    cmake = shutil.which("cmake")
    if not cmake:
        base = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio"
        paths = subprocess.check_output([base / "Installer/vswhere.exe", "-products", "*",
                                         "-prerelease", "-find", "**/cmake.exe"], text=True)
        if not paths.strip():
            raise RuntimeError("Install Visual Studio C++ Build Tools with CMake")
        cmake = paths.splitlines()[0]
    subprocess.run([cmake, "-S", ROOT, "-B", build, "-DBUILD_TESTING=OFF",
                    "-DCMAKE_BUILD_TYPE=Release", *options], check=True)
    subprocess.run([cmake, "--build", build, "--config", "Release", "--target", target], check=True)
    for folder in (build / "Release", build):
        if (folder / filename).is_file():
            return folder / filename
    raise FileNotFoundError(f"CMake built {target} but {filename} was not found under {build}")


def calibration_helper():
    fork = Path(os.getenv("QWEN_LLAMA_BUILD", ROOT / "build/amd-fork-serve")).resolve()
    return native("quant-amd-calibrate", "quant-amd-calibrate.exe", "-DQUANT_GGUF_CALIBRATION=ON",
                  f"-DQWEN_LLAMA_SOURCE={LLAMA_SOURCE}", f"-DQWEN_LLAMA_BUILD={fork}")


def activation_budget(reader, targets, corpus):
    """Bound FP32 captures using the CPU collector's per-line token cap."""
    lines = 0
    with corpus.open("rb") as stream:
        for line in stream:
            line = line.removesuffix(b"\n").removesuffix(b"\r")
            if not line.strip(b" \t"):
                continue
            if len(line) > 1024 * 1024:
                raise ValueError("Calibration line exceeds 1 MiB")
            line.decode("utf-8")
            lines += 1
    if not lines:
        raise ValueError("Empty calibration corpus")
    arch = reader.fields["general.architecture"].contents()
    width = 0
    for t in reader.tensors:
        if t.name not in targets:
            continue
        slots = 1
        if t.name.endswith("_exps.weight"):
            field = reader.fields.get(f"{arch}.expert_used_count")
            if field is None or int(field.contents()) <= 0:
                raise ValueError("Missing active expert count for calibration")
            slots = int(field.contents())
        width += slots * int(t.shape[0])
    return lines * 256 * width * 4


def convert(source, output, corpus=None, *, dry_run=False):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    reader = gguf.GGUFReader(source)
    targets = select(reader)
    alignment = int(reader.alignment)
    size = int(reader.data_offset)
    for t in reader.tensors:
        n = math.prod(targets[t.name]) if t.name in targets else t.data.nbytes
        size += (int(n) + alignment - 1) // alignment * alignment
    temporary = activation_budget(reader, targets, corpus) if corpus else 0
    free = shutil.disk_usage(output.parent).free
    print(f"Architecture: {reader.fields['general.architecture'].contents()}")
    print(f"FFN projections: {len(targets)} / {len(reader.tensors)} total tensors")
    print(f"Mode: {'LDLQ calibration' if corpus else 'weight-only'}")
    print(f"Input: {source.stat().st_size:,} bytes")
    print(f"Estimated output: {size:,} bytes ({size / 2**30:.2f} GiB) at {output}")
    print(f"Temporary activations, upper estimate: {temporary / 2**30:.2f} GiB")
    print(f"Disk space available: {free / 2**30:.2f} GiB", flush=True)
    # Allow for additional encoder metadata and small per-tensor count files.
    required = size + temporary + 4096 * (1 + len(targets))
    if free < required:
        raise ValueError(f"Insufficient disk space. Budget {required:,} bytes including temporary files.")
    if dry_run:
        return
    dll = os.getenv("QWEN_NANO_DLL") or str(native("nano_vulkan", "nano_vulkan.dll"))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "model.gguf"
        activations = None
        if corpus:
            from quant_amd.gguf_calibration import collect_activations
            activations = Path(temp) / "activations"
            collect_activations(calibration_helper(), source, corpus, activations, list(targets))
        write(reader, targets, path, activations, dll)
        # Publish only a complete file. An existing destination always wins.
        if os.name == "nt":
            path.rename(output)
        else:
            os.link(path, output)
    print(f"Saved {output} ({output.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--calibration", type=Path, help="Enable LDLQ with one UTF-8 sample per line")
    parser.add_argument("--dry-run", action="store_true", help="Check input and disk budget without building or converting")
    args = parser.parse_args()
    output = args.output or args.model.with_name(args.model.stem + "-trellis2.gguf")
    try:
        convert(args.model, output, args.calibration, dry_run=args.dry_run)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Quantization failed: {error}\n")


if __name__ == "__main__":
    main()
