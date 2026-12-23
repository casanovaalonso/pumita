"""Dump and verify the representative Qwen PAIR1 intermediates after build.py --batch.

All arrays are C-order little-endian. The inner and reconstructed matrices
have shape [in,out], and db stores [in/16,16,16] diagonal factor blocks.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from build import BUILD, ROOT, ZIG


STAGE = BUILD / "sushi-dump"
EXE = STAGE / "sushi-dump.exe"


def compile_oracle():
    source = BUILD / "sushi-cpu-batch"
    if not (source / "main.zig").exists():
        raise FileNotFoundError("Run build.py --batch first to stage the CPU reference")
    shutil.copytree(source, STAGE, dirs_exist_ok=True)
    main = STAGE / "main.zig"
    text = main.read_text(encoding="utf-8")
    text = text.replace("    var q = try quant.quantizeNamed(",
                        "    quant.dump_io = io;\n    var q = try quant.quantizeNamed(")
    main.write_text(text, encoding="utf-8")
    path = STAGE / "src/bento/codecs/quantize.zig"
    text = path.read_text(encoding="utf-8")
    start = text.index("pub fn quantizeTensor(")
    prefix, core = text[:start], text[start:]
    taps = {
        "defer reg.deinit(allocator);": [
            ("sign_in", "sign_in"), ("sign_out", "sign_out"), ("inner", "reg.inner"),
            ("suh", "reg.suh"), ("svh", "reg.svh"),
        ],
        "try rotatedHessianInto(rotated, h, reg.suh);": [("rotated", "rotated")],
        "try factorRotated(null, allocator, l, db, rotated, in);": [
            ("l", "l"), ("db", "db.?"),
        ],
        "const g = try globalScale(allocator, &enc, dec.codebook, reg.inner, in, out);": [
            ("g", "&[_]f32{g}"),
        ],
        "try ldlq(allocator, &enc, reg.inner, l, in, out, packed_out, recon);": [
            ("rec", "recon.?"), ("packed_out", "packed_out"),
        ],
        "_ = try refitSvhFromLd(allocator, reg.inner, recon.?, l, blocks, reg.suh, suh, reg.svh, g, in, out, svh);": [
            ("suh_bits", "suh"), ("svh_bits", "svh"),
        ],
    }
    for anchor, fields in taps.items():
        if core[:core.index("const Fixture = struct")].count(anchor) != 1:
            raise ValueError(f"Sushi quantizeTensor changed near {anchor}")
        extra = "".join(f'\n    try saveDump("{field}.bin", {expr});' for field, expr in fields)
        core = core.replace(anchor, anchor + extra, 1)
    helper = """
pub var dump_io: std.Io = undefined;
fn saveDump(comptime path: []const u8, values: anytype) !void {
    try std.Io.Dir.cwd().writeFile(dump_io, .{
        .sub_path = path, .data = std.mem.sliceAsBytes(values),
    });
}
"""
    path.write_text(prefix + core + helper, encoding="utf-8")
    subprocess.run([
        ZIG, "build-exe", "-O", "ReleaseFast", "-fstrip",
        "--cache-dir", "local-cache", "--global-cache-dir", "global-cache",
        "-femit-bin=sushi-dump.exe", "--dep", "sushi_trellis",
        "-Mroot=main.zig", "--dep", "sushi_trellis_spec",
        "-Msushi_trellis=src/trellis/sources/root.zig", "-Msushi_trellis_spec=src/trellis_spec.zig",
    ], check=True, cwd=STAGE)


def verify(base, name, run):
    down = name == "down"
    k, m = (512, 2048) if down else (2048, 512)
    one = base / "one"
    out = base / "oracle" / name
    expected = (one / f"cpu-{name}.bin").read_bytes()
    if run:
        out.mkdir(parents=True, exist_ok=True)
        h = one / ("hidden.bin" if down else "input.bin")
        subprocess.run([EXE, one / f"{name}.bin", h, STAGE / f"{name}.bin",
                        str(k), str(m), "42", name], check=True, cwd=out)
    sizes = dict(sign_in=k*4, sign_out=m*4, inner=k*m*4, suh=k*4, svh=m*4,
                 rotated=k*k*8, l=k*k*4, db=k*16*4, g=4, rec=k*m*4,
                 packed_out=k*m//256*36*2, suh_bits=k*2, svh_bits=m*2)
    for field, size in sizes.items():
        if (out / f"{field}.bin").stat().st_size != size:
            raise ValueError(f"{name}/{field} size mismatch")
    actual = b"".join((out / f"{key}.bin").read_bytes()
                      for key in ("packed_out", "suh_bits", "svh_bits"))
    if actual != expected or (STAGE / f"{name}.bin").read_bytes() != expected:
        raise ValueError(f"{name} differs from CPU reference")
    verify_fields(out, k, m)
    print(name, "verified", len(sizes), "fields", sha256(actual).hexdigest(), flush=True)


def verify_fields(out, k, m):
    """Cross-check reconstructed inner weights using Caldera's independent decoder."""
    sys.path.insert(0, str(BUILD / "caldera"))
    try:
        import stq
    finally:
        sys.path.pop(0)

    def read(field, dtype="<f4"):
        return np.fromfile(out / f"{field}.bin", dtype=dtype)

    for field in ("sign_in", "sign_out", "inner", "suh", "svh", "l", "db", "g", "rec", "rotated"):
        if not np.isfinite(read(field, "<f8" if field == "rotated" else "<f4")).all():
            raise ValueError(f"Nonfinite {out.name}/{field}")
    expected_suh = (read("suh") / read("g")).astype("<f2").view("<u2")
    np.testing.assert_array_equal(expected_suh, read("suh_bits", "<u2"))
    tiled = stq.tile_weights(read("packed_out", "<u2").reshape(-1, 36), 36)
    rec = tiled.view("<f2").astype("<f4").reshape(k // 16, m // 16, 16, 16)
    np.testing.assert_array_equal(rec.transpose(0, 2, 1, 3).reshape(-1), read("rec"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "build/trellis-hip/qwen33")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        compile_oracle()
    for projection in ("gate", "up", "down"):
        verify(args.root.resolve(), projection, not args.verify_only)
