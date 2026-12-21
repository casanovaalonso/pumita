"""Run CPU/GPU parity fixtures against the standalone p7_vulkan CMake target."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile
import sys

import numpy as np


def dispatch(build, exe, gpu, directory, mode, shader, rows, cols, parameter, payload):
    fixture = directory / "fixture.bin"
    output = directory / "output.bin"
    fixture.write_bytes(struct.pack("<4I", rows, cols, parameter, len(payload) // 4) + payload)
    process = subprocess.run(
        [str(exe), gpu, str(build / f"{shader}.spv"), str(fixture), str(output), mode],
        capture_output=True, text=True,
    )
    log = process.stdout + process.stderr
    if process.returncode or any(marker in log for marker in ("Validation Error", "VUID-", "VULKAN ERROR")):
        raise RuntimeError(log)
    if f"selected={gpu}" not in log:
        raise RuntimeError(f"Vulkan did not select {gpu}\n{log}")
    return np.fromfile(output, dtype="<f4")


def trellis(run, rng):
    for rows, cols in ((65, 192), (9, 768), (5, 4096)):
        symbols = rng.integers(0, 4, (rows, cols), dtype=np.uint8)
        scales = rng.uniform(0.01, 2, (rows, cols // 64)).astype("<f2")
        vector = rng.normal(size=cols).astype("<f4")
        four = symbols.reshape(-1, 4)
        blob = (four[:, 0] | four[:, 1] << 2 | four[:, 2] << 4 | four[:, 3] << 6)
        blob = blob.tobytes() + scales.tobytes()
        blob += bytes(-len(blob) % 4)
        for k in (6, 8, 12):
            table = rng.normal(size=1 << k).astype("<f4")
            decoded = np.empty((rows, cols), dtype=np.float64)
            for row, row_symbols in enumerate(symbols.tolist()):
                for col, scale in enumerate(scales[row]):
                    start = 64 * col
                    group = row_symbols[start:start + 64]
                    history = [0] * (k // 2 - 1) + group
                    for pos in range(64):
                        digits = history[pos:pos + k // 2]
                        index = sum(digit * 4**i for i, digit in enumerate(reversed(digits)))
                        decoded[row, start + pos] = float(table[index]) * float(scale)
            expected = decoded @ vector.astype(np.float64)
            actual = run("trellis", "p7_trellis", rows, cols, k,
                         blob + table.tobytes() + vector.tobytes() + bytes(rows * 4))
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=6e-5)
            print(f"trellis k={k} shape={rows}x{cols} max_abs={max(abs(actual - expected)):.3g}")


def h64(run, rng):
    basis = np.array([[(-1)**((i & j).bit_count()) for j in range(64)]
                      for i in range(64)], dtype=np.float64) / 8
    for cols in (64, 768, 4096):
        rows = 3
        vector = rng.normal(size=(rows, cols)).astype("<f4")
        for seed in (0, 1, 42, 0xFFFFFFFF):
            sign = []
            for j in range(1, cols + 1):
                bit = ((j * 2654435761) ^ (j * j * 2246822519)) >> 31 & 1
                if seed:
                    z = (j + seed * 0x9E3779B9) & 0xFFFFFFFF
                    z = ((z ^ (z >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
                    z = ((z ^ (z >> 15)) * 0x846CA68B) & 0xFFFFFFFF
                    bit ^= (z ^ (z >> 16)) >> 31
                sign.append(1 - 2 * bit)
            expected = ((vector * sign).reshape(rows, 64, cols // 64)
                        .transpose(0, 2, 1) @ basis).reshape(-1)
            payload = vector.tobytes() + bytes(vector.nbytes)
            actual = run("h64", "p7_h64", rows, cols, seed, payload)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=6e-7)
            if seed == 0:
                legacy = run("h64", "engine_h64", rows, cols, seed, payload)
                np.testing.assert_array_equal(actual.view("<u4"), legacy.view("<u4"))
            print(f"h64 seed={seed} shape={rows}x{cols} max_abs={max(abs(actual - expected)):.3g}")


def encoded(run):
    """Use actual converter bytes, including a nonzero sign seed."""
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import torch
    import p2
    import p3
    rng=torch.Generator().manual_seed(7)
    for k,cols in ((6,768),(8,4096),(12,768),(12,4096)):
        rows=4
        x=torch.randn(3,cols,generator=rng)
        w=torch.randn(rows,cols,generator=rng)*0.02
        t=p2.table(k,7,'cpu')
        blob=p2.encode(p3.rotate(w,17),p3.rotate(x[:2],17),t)
        raw=x[2].numpy().tobytes()
        rotated=run("h64","p7_h64",1,cols,17,raw+bytes(len(raw)))
        got=run("trellis","p7_trellis",rows,cols,k,
                blob+t.numpy().tobytes()+rotated.tobytes()+bytes(rows*4))
        expected=(p2.decode(blob,rows,cols,t)@p3.rotate(x[2:],17).T).flatten().numpy()
        np.testing.assert_allclose(got,expected,rtol=2e-5,atol=6e-5)
        print(f"converter -> Vulkan k={k} max_abs={max(abs(got-expected)):.3g}")


def routed_bank(run, bank=None):
    """Run both stored projections on Vulkan and combine the ten dev routes."""
    from test_p7_routes import RECIPE, SHAPES, make_fixture, read_records
    import p7_lab as lab

    def rotate(vector, seed):
        raw = np.asarray(vector, dtype="<f4").tobytes()
        return run("h64", "p7_h64", 1, len(vector), seed, raw + bytes(len(raw)))

    def multiply(vector, blob, table, shape, bits):
        rows, cols = shape
        raw = blob + np.asarray(table, dtype="<f4").tobytes()
        return run("trellis", "p7_trellis", rows, cols, bits,
                   raw + vector.tobytes() + bytes(rows * 4))

    with tempfile.TemporaryDirectory() as temp:
        if bank is None:
            folder = Path(temp)
            meta, _, dev, _, _ = make_fixture(folder)
            records, tables = read_records(folder)
            shapes, recipe = SHAPES, RECIPE
        else:
            from lab7_data import load
            folder = bank.resolve()
            meta = lab.read(folder / "manifest.json")
            inputs = lab.read(folder.parent / "inputs.json")
            recipe = lab.Recipe.parse(meta["recipe"])
            shapes = lab.SHAPES
            if (lab.digest(inputs) != meta["identity"] or meta["count"] != 512
                    or meta["shapes"] != [list(s) for s in shapes] or meta["basis"]
                    or (recipe.w1_bits, recipe.w2_bits) != (12, 12)):
                raise ValueError("Expected a layer-7 k=12 bank with unmodified input basis")
            _, dev, _, traces = load(lab.ROOT, inputs["factor"], lab.ROOT / "build/lab7")
            if traces != inputs["traces"]:
                raise ValueError("Mismatched DEV traces")
            table = np.fromfile(folder / "tables.bin", dtype="<f4")
            tables = (table, table)
            widths = [rows * cols * 18 // 64 for rows, cols in shapes]
            records = {}
            with (folder / "experts.bin").open("rb") as stream:
                for expert in dev[1][0].tolist():
                    stream.seek(expert * sum(widths))
                    records[expert] = tuple(stream.read(n) for n in widths)
        x, ids, gates = (tensor[:1] for tensor in dev)
        expected = lab.replay(folder, (x, ids, gates), "cpu", meta)[0].numpy()
        rotated = rotate(x[0].numpy(), meta["seeds"][0][0])
        output = np.zeros_like(expected)
        for expert, gate in zip(ids[0].tolist(), gates[0].tolist()):
            w1, w2 = records[expert]
            pre = multiply(rotated, w1, tables[0], shapes[0], recipe.w1_bits)
            hidden = np.maximum(16 * np.tanh(pre / 16), 0)**2
            encoded = rotate(hidden, meta["seeds"][expert][1])
            output += gate * multiply(encoded, w2, tables[1], shapes[1], recipe.w2_bits)
        if bank is None:
            np.testing.assert_allclose(output, expected, rtol=3e-5, atol=6e-6)
        else:
            rel = np.linalg.norm(output-expected) / np.linalg.norm(expected)
            if not np.isfinite(rel) or rel > 3e-5:
                raise AssertionError(f"Real bank relative L2 mismatch: {rel}")
            print(f"Layer 7 k=12 DEV token 0 relative L2={rel:.8g}")
        print(f"Vulkan P7 W1 -> host activation -> Vulkan W2 -> host mix "
              f"routes={ids.shape[1]} max_abs={max(abs(output-expected)):.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--gpu", default="AMD Radeon RX 9070 XT")
    parser.add_argument("--bank", type=Path, help="Also test the first DEV token of a k=12 P7 bank")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        def run(*fixture):
            return dispatch(args.build.resolve(), args.exe.resolve(), args.gpu,
                            Path(temp), *fixture)

        rng = np.random.default_rng(20261220)
        trellis(run, rng)
        h64(run, rng)
        encoded(run)
        routed_bank(run)
        if args.bank is not None:
            routed_bank(run, args.bank)


if __name__ == "__main__":
    main()
