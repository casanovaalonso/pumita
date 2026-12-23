# FP64 Gram preparation for resident LDLQ

[Recorded measurements](../../results/trellis-amd/smol-ldlq-fp64.json)
use the layer 0 SmolLM2 projections and seeded input second moments from
the [resident Vulkan experiment](../../docs/validacion-amd/smol-ldlq-matrix.md).
The test covers two factors and three isolated matrices. It excludes text
processing, model inference, file serialization and benchmark scoring.

| Median ms | Previous CPU | Tiled CPU | HIP + tiled checks |
| --- | ---: | ---: | ---: |
| Width 576 | 9.85 | 7.20 | 6.39 |
| Width 1536 | 124.61 | 83.20 | 29.16 |
| Prepare both | 134.21 | 90.46 | 35.65 |
| Resident Vulkan encoding | 38.76 | 38.23 | 38.04 |
| Total | 173.81 | 130.00 | 73.77 |

Use each of the six possible orders twice after one warmup per arm.
Report independent medians. HIP won all twelve warm rounds. Validate
each FP32 factor array byte for byte against the prior CPU recipe and
compare all packed matrices against host feedback outside the timed region.
The three hashes also match the earlier resident experiment.

The measured HIP setup was 6025 ms for two handles and workspaces.
The first HIP trial took another 281 ms. At these medians the startup
cost would take roughly 111 repetitions of this exact workload to recover
versus tiled CPU. That is an extrapolation for a fresh process. An existing
HIP context, other matrix sizes or different clocks can change it.
Do not extrapolate these timings to a complete model.

## Design

The default CPU check visits the lower half in strips. Exact matches
skip tolerance arithmetic. Mismatches compare both directions because the
relative tolerance depends on the right operand. Inputs must remain finite.

The experimental Windows HIP library keeps a reusable workspace per width.
It rotates both axes with signed FP64 H64, sends the diagonal to NumPy for
the same ridge calculation, runs hipSOLVER Dpotrf, then downloads a dense
FP64 lower triangle. Block inverses and final packing remain on CPU.
HIP and Vulkan communicate through host memory. No torch dependency or
new runtime requirement is introduced for the default encoder.

The standalone checker covers two sample counts, fixed and adaptive damping,
and widths 64, 128, 576 and 1536. The maximum relative Frobenius residual
of L times its transpose against the damped matrix was 7.37e-16 or less.
It also checks zero energy, indefinite inputs, reuse after a failed
factorization and use after close. Bitwise parity is only asserted for
the benchmark inputs on this machine.

## Reproduce

Use x64 Developer PowerShell, HIP SDK 6.4 and MSVC 14.51. Start at the
repository root with the local SmolLM2 snapshot and the fresh Vulkan
build from the resident experiment. Use hipInfo.exe to select only the
discrete gfx1201 device. On this host the integrated device was index 0.
The three Clang header guards work around conflicting math declarations
for this standalone build only. Do not apply them globally.

~~~powershell
$env:PATH = "$env:HIP_PATH/bin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
New-Item -ItemType Directory -Force build/ldlq-matrix | Out-Null
$lib = 'build/ldlq-matrix/gram.dll'
clang++ -x hip --offload-arch=gfx1201 -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ -D__CLANG_HIP_CMATH_H__ -D__CLANG_CUDA_COMPLEX_BUILTINS -O3 -std=c++20 -shared -ffp-contract=off experiments/ldlq_fp64/gram.hip -o $lib "-L$env:HIP_PATH/lib" -lamdhip64 -lhipsolver
python -B experiments/ldlq_fp64/check.py $lib
python -B experiments/ldlq_fp64/compare.py $lib build/ldlq-check-vk/nano_vulkan.dll
~~~
