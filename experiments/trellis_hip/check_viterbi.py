"""Check all pre-refit HIP paths against exhaustive CPU DP. Run with DLL [--circular]."""
import argparse
import ctypes as ct
from _ctypes import FreeLibrary
import os
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ARGS = [ct.POINTER(ct.c_float)] * 3 + [ct.POINTER(ct.c_uint), ct.c_uint, ct.c_uint]


def cases():
    source = Path(os.environ.get("QWEN_LLAMA_SOURCE", HERE.parents[2] / "llama.cpp"))
    data = (source / "ggml/src/trellis2-table.inc").read_text().split("\n", 1)[1]
    levels = [float(v) for v in data.replace("f", "").strip().rstrip(",").split(",")]
    if len(levels) != 4096:
        raise ValueError("Expected 4096 frozen levels")
    rng = Random(76543)
    yield ("random", 17, [rng.uniform(-2, 2) for _ in range(64 * 17)],
           [rng.uniform(.1, 3) for _ in range(64)], levels)
    yield ("zero", 1, [0.] * 64, [1.] * 64, levels)
    yield ("ties", 9, [rng.randint(-4, 4) / 4 for _ in range(64 * 9)],
           [rng.choice((.5, 1., 2.)) for _ in range(64)],
           [rng.randint(-2, 2) / 2 for _ in range(4096)])
    # Every transition emitting symbol 2 is optimal at all three scales.
    yield ("symbol2", 1, [1.] * 64, [1.] * 64, [0., 0., 1., 0.] * 1024)


def compare(cpu, probe, circular):
    for name, rows, values, weights, table in cases():
        target = (ct.c_float * (64 * rows))(*values)
        diagonal = (ct.c_float * 64)(*weights)
        levels = (ct.c_float * 4096)(*table)
        words = (ct.c_uint * (3 * rows * 4))()
        if probe:
            ct.memset(words, 0xa5, ct.sizeof(words))
            error = probe(target, diagonal, levels, words, rows, circular)
            if error:
                raise RuntimeError(error.decode(errors="replace"))
        for trial in range(3):
            for row in range(rows):
                xs = (ct.c_float * 64)(*target[row::rows])
                expected = (ct.c_uint * 4)()
                cpu(xs, diagonal, levels, expected, trial, circular)
                known = {"zero": 0, "symbol2": 0xaaaaaaaa}.get(name)
                if known is not None and list(expected) != [known] * 4:
                    raise AssertionError(f"CPU failed {name}: {list(expected)}")
                if probe:
                    offset = 4 * (trial * rows + row)
                    for i, value in enumerate(expected):
                        hip = words[offset + i]
                        if value != hip:
                            raise AssertionError(
                                f"{name} circular={circular} trial={trial} row={row} "
                                f"word={i} CPU={value:08x} HIP={hip:08x}")
        mode = "HIP vs CPU" if probe else "CPU smoke"
        print(f"PASS {mode} {name} circular={circular}: {rows} rows x 3 trials x 4 words")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, nargs="?")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--circular", action="store_true")
    args = parser.parse_args()
    if bool(args.dll) == args.cpu_only:
        parser.error("Provide a HIP DLL or --cpu-only")
    bin_dir = Path(os.environ["HIP_PATH"]) / "bin"
    with TemporaryDirectory() as tmp, os.add_dll_directory(str(bin_dir)):
        dll = Path(tmp) / "cpu.dll"
        subprocess.run([bin_dir / "clang++.exe", "-O2", "-mfma", "-ffp-contract=off",
                        "-shared", HERE / "viterbi_cpu.cpp", "-o", dll], cwd=tmp, check=True)
        helper = ct.CDLL(str(dll))
        try:
            cpu = helper.cpu_path
            cpu.argtypes, cpu.restype = ARGS, None
            probe = None
            if args.dll:
                probe = ct.CDLL(str(args.dll.resolve())).viterbi_probe
                probe.argtypes, probe.restype = ARGS, ct.c_char_p
            compare(cpu, probe, args.circular)
        finally:
            FreeLibrary(helper._handle)


if __name__ == "__main__":
    main()
