"""Raw block geometry and the existing encoder library contracts."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class Codec:
    name: str
    block_weights: int
    block_bytes: int
    library: str
    pack_symbol: str | None = None

    def validate_library(self, module):
        if self.pack_symbol is not None and not callable(getattr(module, self.pack_symbol, None)):
            raise ValueError(f"Expected encoder export {self.pack_symbol}")
        if self.name == "h64" and (
            getattr(module, "trellis_mode", lambda: 0)() != 2
            or getattr(module, "trellis_ablation", lambda: 0)() != 3
        ):
            raise ValueError("Expected the refined circular H64 encoder")


# Keep Q4 before H64: this is the historical CLI loading and receipt order.
_CODECS = MappingProxyType({
    "q4": Codec("q4", 64, 34, "qwen_mixed_probe.dll", "qwen_pack_q4"),
    "h64": Codec("h64", 64, 18, "trellis_tiled.dll"),
})


def codec_spec(codec: str) -> Codec:
    try:
        return _CODECS[codec]
    except (KeyError, TypeError):
        raise ValueError("Unknown codec: expected 'h64' or 'q4'") from None


def matrix_bytes(rows: int, cols: int, codec: str) -> int:
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 1 or cols % 64:
        raise ValueError("Expected positive matrix dimensions with columns divisible by 64")
    spec = codec_spec(codec)
    return rows * (cols // spec.block_weights) * spec.block_bytes


def encoder_libraries(folder: Path, plan) -> tuple[Path, ...]:
    """Select only the libraries used by the plan, without loading a device."""
    used = {codec for layer in plan.decisions for codecs in layer for codec in codecs}
    for codec in used:
        codec_spec(codec)
    return tuple(Path(folder) / spec.library for name, spec in _CODECS.items() if name in used)


def validate_encoder_library(path: Path, module):
    for spec in _CODECS.values():
        if Path(path).name == spec.library:
            spec.validate_library(module)
            return
    raise ValueError("Unknown encoder library")


def validate_scales(payload, codec, location):
    spec = codec_spec(codec)
    if not len(payload) or len(payload) % spec.block_bytes:
        raise ValueError(f"Invalid matrix at {location}: incomplete {codec} blocks")
    scales = np.frombuffer(payload, dtype="<u2")[:: spec.block_bytes // 2]
    if ((scales == 0) | (scales >= 0x7C00)).any():
        raise ValueError(f"Invalid matrix at {location}: invalid FP16 scale")
