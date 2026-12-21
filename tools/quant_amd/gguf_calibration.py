"""Collect FFN inputs from llama.cpp and form projection second moments."""

from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


_PROJECTION = re.compile(r"blk\.[0-9]+\.ffn_(gate_up|gate|up|down)(_exps|_shexp)?\.weight")


def _check_name(name):
    if not _PROJECTION.fullmatch(name):
        raise ValueError(f"Invalid GGUF FFN projection name: {name}")


def collect_activations(helper, model, corpus, output, tensor_names, tokens_per_line=256):
    """Run CPU inference on independent UTF-8 lines and capture requested FFN inputs."""
    names = list(tensor_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct FFN projection names")
    for name in names:
        _check_name(name)
    if not isinstance(tokens_per_line, int) or not 1 <= tokens_per_line <= 4096:
        raise ValueError("tokens_per_line must be between 1 and 4096")

    output = Path(output).resolve()
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Calibration output must be an empty directory")
    with TemporaryDirectory(prefix="quant-amd-calibration-") as work:
        requests = Path(work) / "tensors.txt"
        requests.write_text("\n".join(names) + "\n", encoding="ascii")
        subprocess.run(
            [str(Path(helper).resolve()), str(Path(model).resolve()), str(Path(corpus).resolve()),
             str(output), str(requests), str(tokens_per_line)],
            check=True,
        )
    return output


def projection_moment(output, tensor_name, width):
    """Return full uncentered E[x xᵀ] in the original GGUF column basis."""
    _check_name(tensor_name)
    if not isinstance(width, int) or width <= 0:
        raise ValueError("Expected positive projection width")
    output = Path(output)
    count, width_on_disk = map(int, (output / (tensor_name + ".count")).read_text().split())
    raw = output / (tensor_name + ".f32")
    if count <= 0 or width != width_on_disk or raw.stat().st_size != count * width * 4:
        raise ValueError(f"Invalid activation capture for {tensor_name}")
    rows = np.memmap(raw, mode="r", dtype="<f4", shape=(count, width))
    for start in range(0, count, 256):
        if not np.isfinite(rows[start:start + 256]).all():
            raise ValueError(f"Nonfinite activation capture for {tensor_name}")
    # Multiply in column tiles so temporary Gram storage stays bounded.
    result = np.empty((width, width), dtype=np.float32)
    for start in range(0, width, 256):
        stop = min(start + 256, width)
        result[start:stop] = (rows[:, start:stop].T @ rows) / count
        if not np.isfinite(result[start:stop]).all():
            raise ValueError(f"Nonfinite second moment for {tensor_name}")
    return result
