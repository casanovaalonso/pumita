"""Build a narrow, standalone wrapper around Sushi's CPU tensor quantizer."""
import argparse
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = ROOT / "build/stq-cpu"
ZIG = BUILD / "zig-x86_64-windows-0.17.1/zig.exe"
SUSHI = "28daacddf390e6a8be8b6a2a53c8b18a101247b7"
FILES = (
    "LICENSE",
    "src/trellis_spec.zig",
    "src/trellis/sources/expert_trellis.zig",
    "src/trellis/sources/codebook_tables.zig",
    "src/trellis/sources/test_expect.zig",
    "src/bento/core/test_expect.zig",
    "src/bento/core/safetensors.zig",
    "src/bento/codecs/types.zig",
    "src/bento/codecs/encode.zig",
    "src/bento/codecs/encode_common.zig",
    "src/bento/codecs/pair_search.zig",
    "src/bento/codecs/quantize.zig",
)


def replace_region(text, start, end, replacement):
    a = text.index(start)
    b = text.index(end, a)
    return text[:a] + replacement + text[b:]


def build(hip=None, batch=False):
    label = "sushi-hip" if hip else "sushi-cpu"
    if batch:
        label += "-batch"
    stage = BUILD / label
    for path in FILES:
        dest = stage / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BUILD / "sushi" / path, dest)
    shutil.copyfile(HERE / "main.zig", stage / "main.zig")
    shutil.copyfile(HERE / "pool.zig", stage / "src/bento/core/pool.zig")
    expert = stage / "src/trellis/sources/expert_trellis.zig"
    # This Metal-only import occurs inside an unrelated test.
    expert.write_text(expert.read_text(encoding="utf-8").replace(
        '@import("kernels_source_i8.zig")', 'struct {}'), encoding="utf-8")
    (stage / "src/trellis/sources/root.zig").write_text(
        'pub const format = @import("expert_trellis.zig");\n'
        'pub const codebook_tables = @import("codebook_tables.zig");\n'
    )
    codecs = stage / "src/bento/codecs"
    types = (codecs / "types.zig").read_text(encoding="utf-8")
    types = types[:types.index("pub const metal_search = struct")]
    types = "".join(line for line in types.splitlines(True)
                    if "metal_ctx" not in line and "source.zig" not in line)
    (codecs / "types.zig").write_text(types, encoding="utf-8")
    quant = (codecs / "quantize.zig").read_text(encoding="utf-8")
    # Keep both features at the upstream default. No libc getenv on Windows.
    quant = replace_region(quant, "fn envDefaultOn(", "pub fn svhRefitEnabled",
                           "fn envDefaultOn(_: [*:0]const u8) bool { return true; }\n")
    if hip:
        from batch import enable_callback
        quant = enable_callback(quant, codecs)
    (codecs / "quantize.zig").write_text(quant, encoding="utf-8")
    cmd = [
        str(ZIG), "build-exe", "-O", "ReleaseFast", "-fstrip",
        "--cache-dir", "../local-cache", "--global-cache-dir", "../global-cache",
        "-femit-bin=../" + label + ".exe", "--dep", "sushi_trellis",
        "-Mroot=main.zig", "--dep", "sushi_trellis_spec",
        "-Msushi_trellis=src/trellis/sources/root.zig",
        "-Msushi_trellis_spec=src/trellis_spec.zig",
    ]
    if hip:
        cmd.append(str(hip.resolve()))
    subprocess.run(cmd, check=True, cwd=stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hip", type=Path, help="path to sushi_gpu.lib")
    parser.add_argument("--batch", action="store_true", help="use a separate -batch binary name")
    args = parser.parse_args()
    build(args.hip, args.batch)
