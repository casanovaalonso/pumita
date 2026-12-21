"""Staged GGUF output. The original, vocabulary, and non-FFN tensors stay untouched."""

from pathlib import Path
import numpy as np
from qwen3_trellis import gguf
from .model import TYPE, PROJS, ffn_key


def scale_rows(raw, kind, gain):
    width = {TYPE.TRELLIS2: 18, TYPE.Q4_0: 18, TYPE.Q8_0: 34}[kind]
    if gain.shape != (len(raw),) or not np.isfinite(gain).all() or (gain <= 0).any():
        raise ValueError("Invalid FFN gains")
    blocks = raw.copy().reshape(len(raw), -1, width)
    scales = blocks[:, :, :2].copy().view("<f2")
    rounded = (scales * gain[:, None, None]).astype("<f2")
    if not np.isfinite(rounded).all():
        raise ValueError("Scale overflow")
    blocks[:, :, :2] = rounded.view("u1")
    return blocks.reshape(raw.shape)


def export(model, path, tag, changes):
    """changes maps tensor names to (quantization type, raw array or .npy path)."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".partial")
    if path.exists() or temp.exists():
        raise FileExistsError(path)
    allowed = {ffn_key(i, p) for i in range(model.depth) for p in PROJS}
    if not changes or changes.keys() - allowed:
        raise ValueError("Expected FFN tensors only")
    reader = model.reader
    writer = gguf.GGUFWriter(temp, "qwen3")
    try:
        for key, field in reader.fields.items():
            if key.startswith("GGUF.") or key in (
                "general.architecture",
                "general.file_type",
                "trellis.encoder",
            ):
                continue
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), field.types[0], sub_type=subtype)
        writer.add_string("trellis.encoder", tag)
        tensors = []
        for t in reader.tensors:
            kind, raw = changes.get(t.name, (t.tensor_type, t.data))
            if isinstance(raw, Path):
                raw = np.load(raw, mmap_mode="r")
            if t.name in changes:
                block, size = gguf.GGML_QUANT_SIZES[kind]
                cols, rows = map(int, t.shape)
                if raw.dtype != np.uint8 or raw.shape != (rows, cols // block * size):
                    raise ValueError(f"Bad packed shape for {t.name}")
            writer.add_tensor_info(t.name, raw.shape, raw.dtype, raw.nbytes, kind)
            tensors.append(raw)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for raw in tensors:
            writer.write_tensor_data(raw)
    finally:
        writer.close()
    temp.rename(path)
