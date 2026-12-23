"""Check a device-side PAIR1 implementation against frozen Sushi tensors."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from qwen_layer import inputs, weights, moments, NAMES, SIZE, WIDTH, MID, N

FIELDS = ["inner", "suh", "svh", "l", "db", "rec", "g", "rotated"]


class Capture(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in FIELDS]


class Device:
    def __init__(self, path, root):
        with os.add_dll_directory(str(Path(os.environ["HIP_PATH"]) / "bin")):
            self.fn = ct.CDLL(str(path.resolve())).stq_encode
        self.fn.argtypes = [ct.c_void_p] * 6 + [ct.c_uint, ct.c_uint, ct.POINTER(Capture)]
        self.fn.restype = ct.c_char_p
        self.root = root
        lut = root / "sushi_lut.bin"
        self.table = np.fromfile(lut, "<f4", count=131072)
        self.perm = np.fromfile(lut, "<u4", offset=524288)
        if self.table.size != 131072 or self.perm.size != 256 or not np.isfinite(self.table).all():
            raise ValueError("Invalid PAIR1 lookup file")
        self.signs = {}
        for name in NAMES:
            d = root / "oracle" / name
            signs = [np.fromfile(d / f"sign_{axis}.bin", "<f4") for axis in ("in", "out")]
            self.signs[name] = np.concatenate(signs)
            if self.signs[name].size != WIDTH + MID or not np.all(abs(self.signs[name]) == 1):
                raise ValueError("Invalid fixed seed signs")

    def encode(self, name, matrix, h, debug=None):
        w = np.ascontiguousarray(matrix.T, dtype="f")
        n, m = w.shape
        h = np.ascontiguousarray(h, dtype="f")
        if h.shape != (n, n) or not np.isfinite(w).all() or not np.isfinite(h).all():
            raise ValueError("Invalid weight or moment")
        packed = np.zeros(SIZE // 2 + n + m, "<u2")
        args = [v.ctypes.data for v in (w, h, self.signs[name], self.table, self.perm, packed)]
        t = clock()
        error = self.fn(*args, n, m, debug)
        elapsed = clock() - t
        if error:
            raise RuntimeError(error.decode())
        return packed, elapsed

    def check(self):
        failed = []
        for name in NAMES:
            d = self.root / "oracle" / name
            folder = self.root / "one"
            n, m, gram = (MID, WIDTH, "hidden") if name == "down" else (WIDTH, MID, "input")
            w = np.fromfile(folder / (name + ".bin"), "f").reshape(m, n)
            h = np.fromfile(folder / (gram + ".bin"), "f").reshape(n, n)
            shapes = [n*m, n, m, n*n, n*16, n*m, 1, n*n]
            got = {k: np.empty(count, "d" if k == "rotated" else "f")
                   for k, count in zip(FIELDS, shapes)}
            capture = Capture(*(v.ctypes.data for v in got.values()))
            output, _ = self.encode(name, w, h, ct.byref(capture))
            got["packed_out"], got["suh_bits"], got["svh_bits"] = np.split(output, [SIZE//2, SIZE//2+n])
            for key, a in got.items():
                ref = np.fromfile(d / (key + ".bin"), a.dtype)
                bad = np.flatnonzero(a.view("u" + str(a.itemsize)) != ref.view("u" + str(a.itemsize)))
                if bad.size:
                    j = bad[0]
                    print(name, key, len(bad), j, a[j], ref[j], "max", abs(a.astype("d") - ref).max())
                    failed.append((name, key))
            repeat, seconds = self.encode(name, w, h)
            np.testing.assert_array_equal(output, repeat)
            print(name, seconds, sha256(output).hexdigest())
        if failed:
            raise ValueError(f"Sushi differences {failed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dll", "out", "model", "trace"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--layer", action="store_true")
    args = parser.parse_args()
    dev = Device(args.dll, args.out)
    dev.check()
    if args.layer:
        compare(dev, args)


def compare(dev, args):
    x, ids, _, banks, counts, _, _ = inputs(args)
    original = args.out / "stq-layer.bin"
    expected = json.loads((args.out / "stq-layer.json").read_text())["sha256"]
    if sha256(original.read_bytes()).hexdigest() != expected:
        raise ValueError("Reference pack changed")
    size = SIZE + 2 * (WIDTH + MID)
    times = np.zeros((N, 3))
    digest = sha256()
    with original.open("rb") as control:
        for i in range(N):
            w = weights(banks, i)
            a, b = [v / np.float32(counts[i]) for v in moments(x, ids, i, w)]
            for j, name in enumerate(NAMES):
                payload, times[i, j] = dev.encode(name, w[j], b if j == 2 else a)
                if payload.tobytes() != control.read(size):
                    raise ValueError(f"Payload mismatch at expert {i}, {name}")
                digest.update(payload)
            if i % 8 == 0:
                print(i, times.sum())
    if digest.hexdigest() != expected:
        raise ValueError("Final digest mismatch")
    report = dict(sha256=expected, dll_sha256=sha256(args.dll.read_bytes()).hexdigest(),
                  experts=N, seconds=times.sum(), gate_up_down=times.sum(axis=0).tolist(),
                  timings=times.tolist())
    print(report["seconds"], expected)
    (args.out / "stq-device.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
