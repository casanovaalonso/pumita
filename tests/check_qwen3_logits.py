"""Exercise preflight errors only. No model or Vulkan device is needed."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def main(executable: Path) -> None:
    exe = executable.resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        tokens, output, text = (root / name for name in ("ids.bin", "logits.bin", "text.txt"))
        args = [root / "unused.gguf", "34", "Vulkan0", "luid:0123456789abcdef", tokens, output]

        def reject(command, status, message):
            before = output.read_bytes() if output.exists() else None
            result = subprocess.run([exe, *command], capture_output=True, timeout=10)
            if result.returncode != status or message.encode() not in result.stderr or result.stdout:
                raise AssertionError((command, result.returncode, result.stdout, result.stderr))
            after = output.read_bytes() if output.exists() else None
            if before != after:
                raise AssertionError(f"Unexpected output change for {command}")

        reject([], 1, "usage:")
        reject(args + [text, text], 1, "usage:")
        for index, value in ((1, "-2"), (1, "34x"), (2, ""), (2, "Vulkan"),
                             (3, ""), (3, "Vulkan0"), (3, "luid:"), (3, "pci:0000:01:00.8")):
            bad = args.copy()
            bad[index] = value
            reject(bad, 1, "usage:")

        valid = struct.pack("<256i", *range(256))
        reject(args, 2, "256 int32")
        for malformed in (b"", valid[:-4], valid[:-1], valid + b"\0", valid * 2):
            tokens.write_bytes(malformed)
            reject(args, 2, "256 int32")
        tokens.write_bytes(valid[:-4] + struct.pack("<i", -1))
        reject(args, 2, "negative token")
        tokens.write_bytes(valid)
        reject(args + [text], 2, "UTF-8")
        for malformed in (b"", b"bad\xff", b"\xed\xa0\x80", b"\xf0\x90\x80"):
            text.write_bytes(malformed)
            reject(args + [text], 2, "UTF-8")
        output.write_bytes(b"keep me")
        reject(args, 2, "output")
        text.write_text("España 🦊\n" * 256, encoding="utf-8")
        reject([args[0], "-1", "Vulkan1", "pci:0000:01:00.0", tokens, output, text], 2, "output")

        # Valid batch sizes reach the output guard. Malformed batches must fail
        # before it, including a bad token at the very end of a later window.
        batch = args + ["--batch"]
        reject(batch + ["1"], 2, "output")
        for invalid in ([], ["0"], ["-1"], ["2x"], ["2147483648"], ["2", text]):
            reject(batch + invalid, 1, "usage:")
        pair = valid + struct.pack("<256i", *range(256, 512))
        for malformed in (b"", valid, pair[:-1], pair + b"\0", pair + valid):
            tokens.write_bytes(malformed)
            reject(batch + ["2"], 2, "256 int32")
        tokens.write_bytes(pair[:-4] + struct.pack("<i", -1))
        reject(batch + ["2"], 2, "negative token")
        tokens.write_bytes(pair)
        reject(batch + ["2"], 2, "output")
    print("qwen3_logits preflight checks passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
