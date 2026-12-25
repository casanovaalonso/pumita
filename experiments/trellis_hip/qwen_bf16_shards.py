"""Source-compatible entry point for the packaged Qwen4 BF16 reader."""
from pathlib import Path
import sys

# Permit all historical scripts to run directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pumita.adapters.qwen4 import _shards

if __name__ == "__main__":
    _shards.main()
else:
    # Keep one module object, including callers that patch its dimensions in tests.
    sys.modules[__name__] = _shards
