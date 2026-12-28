"""Compatibility entry for the production Caldera build recipe."""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "native/hip/build_qwen_caldera.py"
spec = spec_from_file_location("_pumita_native_caldera", path)
implementation = module_from_spec(spec)
spec.loader.exec_module(implementation)
if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
