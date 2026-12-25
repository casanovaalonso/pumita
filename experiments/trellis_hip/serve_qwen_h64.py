"""Compatibility entry for the installed Pumita runtime."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pumita.runtime import serve_qwen_h64 as implementation  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(implementation.main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))

sys.modules[__name__] = implementation
