"""Synthetic QG01 preflight checks. No model load or Vulkan enumeration."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def header(count=1, eos=99, options=(1, 2, 3, 4)):
    return struct.pack("<4s6i", b"QG01", count, eos, *options)


def row(kind=0, ids=(7, 8), text=b"ab"):
    return struct.pack(f"<3i{len(ids)}i", kind, len(ids), len(text), *ids) + text


def main(executable: Path):
    exe = executable.resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        source, target = root / "input.bin", root / "output.bin"
        args = [root / "unused.gguf", "34", "Vulkan0", "luid:0123456789abcdef", source, target]
        # A valid request also stops before Backend. Bad batches must fail before
        # the output guard, even when only the last document is malformed.
        sentinel = b"existing output"
        target.write_bytes(sentinel)

        def reject(reason, data=b"", command=None):
            source.write_bytes(data)
            code = 1 if command is not None else 2
            result = subprocess.run([exe, *(args if command is None else command)],
                                    timeout=10, capture_output=True)
            if result.returncode != code or result.stdout or reason.encode() not in result.stderr:
                raise AssertionError((reason, result.returncode, result.stdout, result.stderr))
            if target.read_bytes() != sentinel:
                raise AssertionError("existing output changed")

        reject("usage:", command=[])
        reject("usage:", command=args + ["extra"])
        for index, value in ((0, ""), (1, "-2"), (1, "34x"), (2, ""), (2, "Vulkan"),
                             (3, ""), (3, "pci:0000:01:00.8"), (3, "luid:xyz"), (5, "")):
            bad = args.copy()
            bad[index] = value
            reject("usage:", command=bad)

        for invalid in (b"", b"QG02" + header()[4:], header(0), header(-1), header(eos=-1),
                        header(eos=2), header(eos=151936), header(options=(1, 2, 3, 1)),
                        header(options=(1, 2, -1, 4)), header(options=(1, 2, 3, 151936))):
            reject("header", invalid + row())
        for invalid in (row(-1), row(2), row(ids=()), row(text=b""),
                        struct.pack("<3i", 1, 3, 2**31 - 1), row()[:-1], row()[:10]):
            reject("record", header(2) + row() + invalid)
        reject("negative token", header(2) + row() + row(1, (5, -1)))
        reject("vocabulary", header(2) + row() + row(1, (5, 151936)))
        reject("UTF-8", header() + row(text=b"\xed\xa0\x80"))
        reject("UTF-8", header() + row(text=b"\xf0\x90\x80"))
        reject("trailing", header() + row() + b"\0")
        reject("record", header(2) + row())

        # Generation reserves 512 slots even if the answer could stop at EOS.
        reject("context", header() + row(0, [1] * 40961))
        reject("context", header(2) + row() + row(1, [1] * 40449))
        reject("output", header(2) + row(0, [1] * 40960) + row(1, [2] * 40448))
        reject("output", header(2) + row(1, text="á🦊".encode()) + row())
    print("qwen3_generate preflight checks passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
