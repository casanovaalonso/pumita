# Trellis LDLQ matrix timings on SmolLM2

[Recorded rounds and packed SHA-256 values](../../results/trellis-amd/smol-ldlq-matrix.json)
compare the Python GGUF encoder at commit 52f9603 with the optimized
encoder on the same RX 9070 XT, Vulkan DLL and NumPy 2.4.1.
Each round prepares two Gram factors and encodes layer 0 projections
from SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac.
Gate and up reuse the 576-column factor. Down uses 1,536 columns.
All three packed arrays matched byte for byte in all 12 timed pairs.

| Median milliseconds | Baseline | Optimized |
| --- | ---: | ---: |
| Prepare both factors | 242.07 | 133.93 |
| Gate | 39.83 | 25.90 |
| Up | 39.64 | 26.26 |
| Down | 59.33 | 45.51 |
| Total | 383.58 | 230.75 |

The total fell by 39.8% and improved in every pair. Each median is
computed independently. Warm up both implementations before timing and
alternate their order. Exclude loading weights, constructing the synthetic
second moments, opening Vulkan and verifying the packed bytes. The two
synthetic inputs use 1,024 seeded Gaussian rows per width. These measurements
cover isolated matrices only. They do not measure text quality, calibration
capture, model conversion time or inference speed.

## Implementation

Profiling identified the host H64 rotation as the largest cost. Tile
the transform across independent rows and groups, reusing one scratch
array across all six butterfly stages. Retain the original arithmetic
order for FP32 weights and FP64 second moments. For LDLQ feedback, extract
eight overlapping states per 32-bit window and reverse the six base-4
digits of the table indices once per matrix. Reset the first window at
each block boundary. This leaves the Vulkan shader, beam search, Cholesky
factorization, ridge, file format and inference code unchanged.

## Replay

From the repository root in PowerShell, with the local SmolLM2 snapshot,
the patched sibling llama.cpp tree and the built Vulkan DLL, run the
following. The baseline file is imported as Python code. Use a trusted
revision. The script accepts alternate model, DLL and GPU paths or names.

~~~powershell
New-Item -ItemType Directory -Force build/ldlq-matrix | Out-Null
git show 52f9603:tools/quant_amd/gguf_encoder.py | Set-Content -Encoding utf8 build/ldlq-matrix/baseline.py
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = 'tools'
python -B tests/reference/smol_ldlq_bench.py build/ldlq-matrix/baseline.py --rounds 12
~~~

## Resident Vulkan feedback

A second [paired comparison](../../results/trellis-amd/smol-ldlq-resident.json)
uses the optimized host path above as baseline. Both arms share the same
fresh nano_vulkan build and the same FP64 Gram preparation. The candidate
calls encode_resident explicitly. It uploads the table, factors and
rotated weights together. For each 64-column block in reverse order,
ldlq_step forms the corrected target, trellis_encode searches for codes,
then ldlq_step reconstructs the error for later use. The final block
needs no error update. Vulkan barriers order these commands before one
readback per matrix. CPU packing retains the existing scale checks.

| Median milliseconds, 12 alternating pairs | Host feedback | Vulkan feedback |
| --- | ---: | ---: |
| Prepare both factors | 137.43 | 138.17 |
| Gate | 30.58 | 15.21 |
| Up | 30.01 | 15.14 |
| Down | 47.91 | 30.45 |
| Encode three matrices | 108.89 | 60.55 |
| Total | 245.79 | 199.01 |

Encoding took 44.4% less time and the total took 19.0% less time. Both
improved in 12 of 12 pairs. All packed SHA-256 values match the first
experiment. Compare medians within each run. Preparation dominates the
remaining wall clock time.

Warmup instrumentation counted 45 uploads, 42 reads and 3 explicit flushes
for host feedback versus 3 uploads, 3 reads and zero explicit flushes for
resident feedback. Upload volume increased from 10,676,736 to 23,456,256
bytes because the shader needs the factors. Both downloaded 829,440 bytes.

The resident path is opt-in. The entire matrix and factors must fit the
48 MiB arena. Even a single row of width 4096 exceeds this budget with a
dense FP32 factor. Different CPU BLAS accumulation orders and Vulkan
drivers may change rounding. Retain the host reference for larger inputs
and for cross-platform validation. No public converter default changed.

### Replay on the same machine

Use the Python environment above and an x64 Developer PowerShell with
CMake, Ninja and Vulkan SDK on PATH. Use a fresh build directory.

~~~powershell
cmake -S . -B build/ldlq-check-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DQUANT_DEVICE="AMD Radeon RX 9070 XT"
cmake --build build/ldlq-check-vk --target amd_dispatch -j 4
ctest --test-dir build/ldlq-check-vk -R amd_dispatch --output-on-failure
$dll = "build/ldlq-check-vk/nano_vulkan.dll"
python -B tests/reference/check_resident_ldlq.py $dll
python -B tests/reference/smol_ldlq_bench.py tools/quant_amd/gguf_encoder.py --dll $dll --rounds 12 --resident
~~~

The additional matrix check matched every byte for 11 synthetic cases
from 64 to 3072 input columns, including zero rows, partial workgroups,
panel boundaries and weights with uneven column amplitudes.
