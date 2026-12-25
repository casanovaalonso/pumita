"""Compatibility import for checkout-based HIP experiments (no pip required)."""
from pathlib import Path
import sys

_src = Path(__file__).resolve().parents[2] / "src"
if _src.is_dir():
    sys.path.insert(0, str(_src))

from pumita.quantizers._hip import HipEncoder, check

__all__ = ["HipEncoder", "check"]
