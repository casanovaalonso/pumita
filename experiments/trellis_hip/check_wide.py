"""Compare every HIP trial path with a scalar reference. Usage: check_wide.py DLL WIDTH [--grid 9]."""
import argparse
import ctypes as ct
from ctypes.util import find_library
import os
from pathlib import Path
from random import Random


_math = ct.CDLL("ucrtbase" if os.name == "nt" else find_library("m"))
fma = _math.fmaf
fma.argtypes = [ct.c_float] * 3
fma.restype = ct.c_float
sqrt = _math.sqrtf
sqrt.argtypes = [ct.c_float]
sqrt.restype = ct.c_float


def f32(x):
    return ct.c_float(x).value


FACTORS = tuple(f32(f32(.8) + f32(f32(.2) * trial)) for trial in range(3)) + tuple(
    map(f32, (.6, .7, .9, 1.1, 1.3, 1.4)))


def reference(xs, diagonal, levels, width, trial):
    energy = 0.0
    for x in xs:
        energy = fma(x, x, energy)
    scale = f32(sqrt(f32(energy / 64)) * FACTORS[trial])

    # Start with only reachable states. Stable sorting preserves parent rank
    # then symbol on ties, including when several paths reach the same state.
    beam = [(0.0, 0, 0)]
    for j, x in enumerate(xs):
        children = []
        for cost, state, bits in beam:
            for symbol in range(4):
                child = (4 * state + symbol) % 4096
                d = fma(-scale, levels[child], x)
                total = fma(f32(d * d), diagonal[j], cost)
                children.append((total, child, bits | (symbol << (2 * j))))
        children.sort(key=lambda item: item[0])
        beam = children[:width]
    bits = beam[0][2]
    return [(bits >> shift) & 0xffffffff for shift in range(0, 128, 32)]


def cases():
    rng = Random(76543)
    # Cross a 64-row block boundary and leave a partial block.
    yield ("random", 67, [rng.uniform(-2, 2) for _ in range(64 * 67)],
           [rng.uniform(.1, 3) for _ in range(64)],
           [rng.uniform(-2, 2) for _ in range(4096)])
    # Include a zero-energy row and repeated levels with distinct successors.
    yield ("ties", 9, [rng.randint(-4, 4) / 4 if i % 9 else 0 for i in range(64 * 9)],
           [rng.choice((.5, 1., 2.)) for _ in range(64)],
           [rng.randint(-2, 2) / 2 for _ in range(4096)])


def compare(probe, width, grid=3):
    for name, rows, values, weights, table in cases():
        target = (ct.c_float * (64 * rows))(*values)
        diagonal = (ct.c_float * 64)(*weights)
        levels = (ct.c_float * 4096)(*table)
        words = (ct.c_uint * (grid * rows * 4))()
        ct.memset(words, 0xa5, ct.sizeof(words))
        error = probe(target, diagonal, levels, words, rows, width, grid)
        if error:
            raise RuntimeError(error.decode(errors="replace"))
        for trial in range(grid):
            for row in range(rows):
                expected = reference(target[row::rows], diagonal, levels, width, trial)
                offset = 4 * (trial * rows + row)
                for i, cpu in enumerate(expected):
                    hip = words[offset + i]
                    if hip != cpu:
                        raise AssertionError(
                            f"{name} width={width} trial={trial} row={row} word={i} "
                            f"CPU={cpu:08x} HIP={hip:08x}")
        print(f"PASS {name} width={width}: {rows} rows x {grid} trials x 4 words")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("width", type=int, choices=(4, 8, 16, 32))
    parser.add_argument("--grid", type=int, choices=(3, 9), default=3)
    args = parser.parse_args()
    with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
        lib = ct.CDLL(str(args.dll.resolve()))
        probe = lib.beam_probe
        probe.argtypes = [ct.POINTER(ct.c_float)] * 3 + [
            ct.POINTER(ct.c_uint), ct.c_uint, ct.c_uint, ct.c_uint]
        probe.restype = ct.c_char_p
        compare(probe, args.width, args.grid)


if __name__ == "__main__":
    main()
