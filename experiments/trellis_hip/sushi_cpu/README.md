# Running the Sushi PAIR1 encoder on Windows

> Historical instructions. Use the [archived checkout](../../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

This driver calls Sushi's [CPU tensor quantizer](https://github.com/beamivalice/sushi/blob/28daacddf390e6a8be8b6a2a53c8b18a101247b7/src/bento/codecs/quantize.zig#L2098-L2138)
on one matrix and its normalized input Hessian. It writes one raw tensor
payload. The caller owns calibration, expert selection and model packaging.
See [the Qwen4 experiment](../QWEN_LAYER.md) for the application.

## CPU build and smoke test

Use PowerShell at the repository root with Python 3.11+ and NumPy. Substitute
your Python path as needed. The first step downloads the official portable
[Zig 0.17.1](https://ziglang.org/download/index.json) compiler for x86-64
Windows, the Sushi files listed in [build.py](build.py) at commit
`28daacddf390e6a8be8b6a2a53c8b18a101247b7`, and the two Caldera reader
modules at `52bef0b1751db3b2adfcc7ad9a484d63db241ffb`. [fetch.py](fetch.py)
checks each file against a pinned SHA-256. All dependencies, generated
sources and Zig caches stay under `build/stq-cpu`.

```powershell
$py = '.venv-agent/Scripts/python.exe'
$driver = 'experiments/trellis_hip/sushi_cpu'
& $py -B "$driver/fetch.py"
& $py -B "$driver/build.py" --batch
& $py -B "$driver/check.py" --exe build/stq-cpu/sushi-cpu-batch.exe
```

The test uses deterministic Gaussian weights and a non-diagonal Gram matrix.
It checks the payload size, round-trips the pair-major layout, and rebuilds
the weight via [Caldera's decoder](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/tools/convert/stq.py).
The 128 × 128 check returned relative squared errors of 0.06131090 for
weights and 0.03827992 for outputs on the same activations used to form
the Gram matrix. These are smoke-test values. Use `--in-dim 2048 --out-dim
512` for the larger synthetic gate geometry.

## HIP build for gfx1201

Use a Windows x64 development shell with the HIP 6.4 SDK and MSVC. The
three Clang guards follow the HIP 6.4/MSVC compatibility workaround in
[CMakeLists.txt](../CMakeLists.txt). This builds a separate application.

```powershell
$sdk = $env:HIP_PATH.TrimEnd('\')
$out = 'build/trellis-hip/qwen33'
New-Item -ItemType Directory -Force $out | Out-Null
& "$sdk/bin/clang++.exe" -x hip --offload-arch=gfx1201 -O3 -std=c++20 -shared `
    -ffp-contract=off -DTRELLIS_TILED -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ `
    -D__CLANG_HIP_CMATH_H__ -D__CLANG_CUDA_COMPLEX_BUILTINS `
    experiments/trellis_hip/sushi_gpu.hip -o "$out/sushi_gpu.dll" "-L$sdk/lib" -lamdhip64
& $py -B "$driver/build.py" --batch --hip "$out/sushi_gpu.lib"
$env:PATH = "$(Resolve-Path $out);$sdk/bin;$env:PATH"
```

The HIP driver is `build/stq-cpu/sushi-hip-batch.exe`. Run it from the
directory containing `sushi_lut.bin`. The [Qwen export](../qwen_layer.py)
creates this table. It contains 65,536 pairs of little-endian FP32 values
from `stq.pair_decode(np.arange(65536, dtype="u4"), 36).view("<f2")`
converted to FP32, followed by `stq.tensor_core_perm()` as 256 little-endian
uint32 values. Set the intended HIP device before launching the process.
The first request includes HIP startup and table transfer. Use a warmup
request and compare its output with the repeated request.

## File and streaming interface

```powershell
& build/stq-cpu/sushi-cpu-batch.exe gate.bin input.bin packed.bin 2048 512 42 gate
& build/stq-cpu/sushi-cpu-batch.exe --manifest jobs.tsv
```

The seven TSV columns follow the same order as the command line.

| Argument | Meaning |
|---|---|
| W | Raw FP32 C-order weight matrix, shape `[out,in]` |
| H | Raw FP32 C-order `X.T @ X / token_count`, shape `[in,in]` |
| output | Binary destination, overwritten on success |
| in, out | Positive dimensions divisible by 128 |
| seed, name | Deterministic sign generation, defaults 42 and `expert` in single-job mode |

Use little-endian files. The driver transposes W, calls `quantizeNamed`,
then writes `[in/16,out/16,36]` uint16 words in pack order, `suh[in]` FP16
and `svh[out]` FP16 without padding or a header. For a 2048 × 512 projection,
the file has 300,032 bytes. For Caldera's pair-major layout, reshape codes
to `[IT,OT/2,2,36]`, transpose axes `(1,0,2,3)` and materialize contiguously.

Pass `--manifest -` to feed UTF-8 TSV jobs on stdin with no header. Send
one line per job and flush. Each successful job closes its output before
writing a line ending in `quant_us=<integer>` to stderr. This duration covers
the quantizer, including its allocations and any callback transfers.
File I/O, weight transposition, and external calibration are excluded.
Close stdin to finish. A bad job terminates the process with a nonzero exit.
See `experiments/trellis_hip/qwen_sushi.py` in the archived checkout for a streaming caller.

## Scope and attribution

The driver fixes `PAIR1` to `pair1-w16-v1`, rate `n = 36` (2.25 bpw),
automatic output scales, and the library's full pin pass of 128 scalar
weights (64 pairs per side), with the int8-aware objective off. The build
pins global scale v2 and SVH refitting on. It omits unused Metal and test
imports. The CPU factorization uses Sushi's fallback with a null pool,
while the search retains up to eight native worker threads.

In the HIP variant [batch.py](batch.py) rewrites only the staged source.
It batches scale samples per candidate and output tiles per LDLQ block
through [sushi_tiles](../sushi_gpu.hip). The CPU still performs the
factorization, feedback, scale selection and refit. This is a fixed-rate
experiment. The recipe used for community mixed-rate Basalt files remains
unverified.

Sushi copyright © 2026 Theinruj Toranavikrai and David Dalcu.
The [MIT license](https://github.com/beamivalice/sushi/blob/28daacddf390e6a8be8b6a2a53c8b18a101247b7/LICENSE)
is copied to every staging directory. Retain the copyright and permission
notice with any distribution. Sushi's [NOTICE](https://github.com/beamivalice/sushi/blob/28daacddf390e6a8be8b6a2a53c8b18a101247b7/NOTICE#L603-L618)
credits EXL3 as a format and quantization reference. The HIP adaptation
includes the MIT notice in [sushi_pair.hpp](../sushi_pair.hpp).
