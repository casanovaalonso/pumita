"""Compatibility entry for the installed Pumita runtime."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pumita.runtime import qwen_hip_sdk as implementation  # noqa: E402

sys.modules[__name__] = implementation
