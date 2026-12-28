"""Historical entry point for the packaged Qwen4 teacher."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pumita.adapters.qwen4 import teacher

if __name__ == "__main__":
    teacher.main()
else:
    sys.modules[__name__] = teacher
