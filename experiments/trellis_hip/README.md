# Historical Pumita and Trellis experiments on AMD HIP

For current use, follow the [Windows kit](../../docs/pumita-windows.md).
The [archive guide](../../docs/legacy-experiments.md) identifies the original scripts.

**[Run H64 or D275 on Windows](../../docs/qwen4-amd-windows.md)** ·
[Build and validate](QWEN_H64_WINDOWS.md) · [Quantize a mixed pack](QWEN_H64_MIXED.md) ·
[Compare with STQ](QWEN_D275.md#development-measurements)

The current Qwen4 release uses ROCm/HIP 7.2.1 and Caldera.
The HIP 6.4 setup further down reproduces earlier matrix experiments.

## Resident Trellis LDLQ research

For the full Qwen4 model, see the [BF16 encoder](QWEN_BF16.md),
[Caldera reader pilot and partial STQ comparison](QWEN_CALDERA_RUN.md)
and [rocBLAS parity results](QWEN_ROCBLAS.md). These experiments use
the Caldera fork and a separate model format.

The [512-token benchmark](QWEN_DECODE_512.md) compares uniform H64 and
Caldera STQ, including prefill, decode and the effect of expert placement.
The [H64 placement study](QWEN_PLACEMENT.md) tests whether calibration
frequency or grouping frequently coactivated experts improves generation.
After a [silent failure](QWEN_H64_INCIDENT.md), the [corrected HIP replay](QWEN_H64_REPLAY.md)
passed parity and improved pooled decode by 3.43%. The local
[RX 9070 XT launcher](serve_qwen_h64.py) uses frequency by default.
The [mixed precision experiment](QWEN_MIXED.md) compares three packs
on paired MMLU and ARC-Challenge development subsets.

Experimental matrix backend for Windows and Radeon RX 9070 XT (gfx1201).
It accepts the existing 4,096 FP32 levels, a host FP64 Gram and FP32 weight
rows. It returns an array of 18-byte GGUF blocks. It does not collect
activations, write a model or change the default converter.

The [Qwen4 layer comparison](QWEN_LAYER.md) benchmarks this encoder and
Sushi PAIR1 on the same 256 routed experts, using Caldera to decode PAIR1.
The [follow-up](QWEN_WIDTHS.md) covers wider beams, output mixing,
scale search and the HIP port of PAIR1.
The [Viterbi and scale fitting experiment](VITERBI.md) compares exact
fixed-scale path search with both beams and measures the effects of
channel fitting. The circular variant requires a separate decoder.
The [three-layer study](THREE_LAYERS.md) tests down compensation, block
curvature, refinement, adaptive damping and joint fitting at 2.25 bits
per weight on fresh Qwen4 inputs.
The [fixed-rate follow-up](QUALITY.md) compares interleaved H128,
reciprocal channel scaling and closed paths with full-block scoring.
It also replays the archived Sushi pack on the same layer-33 windows.

The [RX 9070 XT profiling guide](RADEON.md) covers hardware capture,
wave overlap and bandwidth. The [Ember FP64 comparison](EMBER_CHOLESKY.md)
documents the default row solve on gfx1201. Set TRELLIS_SOLVE_ROWS=OFF
to reproduce earlier tiled encoder controls.

See the [newer tiled Cholesky comparison](CHOLESKY.md) for GPU Gram validation,
fresh-process checks, and 36 rounds with both HIP factorization backends.

See [independent matrix batches](BATCH.md) for per-expert calibration,
workspace sizes and the comparison against serial tiled HIP.
The [Ember precision check](EMBER.md) explains the five resident Vulkan
differences and the optional rounded shader.
See [resident scheduling](PIPELINE.md) for a measured choice of batch size,
streams and graph capture, with exact comparisons on Ember experts.
The [three-layer Ember experiment](MULTI.md) adds device handoff, profiling,
four-stream scheduling and a paired kernel comparison.
The [isolated search sweep](SEARCH.md) compares Windows HIP runtimes,
thread counts, table storage and grouped device copies on the same weights.

## Initial results

[Raw layer 0 timings, hashes and parity](../../results/trellis-amd/smol-hip-vulkan.json)
cover SmolLM2-135M-Instruct, revision 12fd25f77366fa6b3b4b768ec3050bf629380bac.
Use actual BF16 gate, up and down projections and two synthetic input
second moments (1,024 Gaussian rows per width, seed 42). Each arm reuses
the 576-column factor for gate and up and prepares a 1,536-column factor
for down. The comparison rotates four arms over 12 timed rounds, after
one warmup each. Use wall time through the blocking output copy, excluding
file loading, Gram construction, setup and verification.

| Median ms | Prepare | Encode | Total |
| --- | ---: | ---: | ---: |
| HIP preparation + Vulkan | 34.51 | 38.08 | 72.84 |
| HIP preparation + Vulkan, paired gate/up | 35.04 | 33.78 | 68.71 |
| Resident HIP | 27.16 | 10.96 | 38.30 |
| Resident HIP, paired gate/up | 27.33 | 11.08 | 38.27 |

For separate matrices, HIP reduced encoding time by 71.2% (3.47x) and
total time by 47.4% (1.90x). For paired matrices total time fell by 44.3%.
Both comparisons favored HIP in all 12 rounds. Medians are independent.
Pairing includes the cost of concatenating input rows. The small total
difference between the two HIP modes is insufficient to prefer batching.

The hybrid arm uses the earlier [FP64 HIP library](../ldlq_fp64/README.md)
and [resident Vulkan encoder](../../docs/validacion-amd/smol-ldlq-matrix.md).
The comparison includes changes in data movement, layout and implementation.
It cannot isolate an intrinsic API speed advantage. HIP initialization was
shared. The first arm paid 5.83 seconds of setup. The second arm's 9.5 ms
is not a standalone cold start. These are isolated projection timings.
No inference, perplexity, KL or end-to-end conversion was performed.

## Implementation and references

- [factor.hpp](factor.hpp) keeps both H64 rotations, ridge, hipSOLVER
  Cholesky, triangular block solves and normalized importance on the device.
  The GPU validates Gram values and symmetry. Python selects the ridge ratio.
- [encoder.hip](encoder.hip) handles the signed H64 weight transform and
  right-to-left 64-column feedback in 512-column panels. Only the Gram,
  levels and weights enter from the host. Factors stay on the GPU. Status
  words and final packed bytes return. Use one workspace per input width
  on its creating thread, without changing the active HIP device.
- [beam.hpp](beam.hpp) runs three independent scale trials concurrently.
  Each keeps four paths, compares 16 extensions per step in stable order,
  packs the winning scale and symbols, then decodes overlapping windows
  for the next correction. Invalid costs and unrepresentable scale sets
  fail instead of returning stale output.
- [LookAtMyQuant, LDLQ](https://github.com/ShinMegamiBoson/lookatmyquant/blob/2de6663dd2d704337b6eecae820d210734825814/opgraph/ldlq_gpu.py#L15-L48)
  illustrates delayed error updates across panels. Our panel boundaries,
  direction, damping and weighted beam follow the local Vulkan reference.
- [Caldera's Hadamard implementation](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/src/kernels/cuda/exl3_kernels.cu#L239-L256)
  motivated five wave-local shuffle stages and one cross-wave shared
  exchange for H64. Its [matrix batching](https://github.com/yassinsolim/caldera/blob/52bef0b1751db3b2adfcc7ad9a484d63db241ffb/src/kernels/cuda/exl3_kernels.cu#L1788-L1808)
  motivated the paired projection trial. These are independent adaptations
  of execution patterns from inference. The packed format remains Trellis2.

## Numerical checks and remaining issue

All 41,472 layer 0 blocks matched the host-feedback reference in every arm
and round. Early tests with nearest rounding changed scale bits. Switching
to round-toward-zero, explicit FMA at selected operations and a native
reciprocal restored parity on this driver. Changing contraction flags can
change beam winners. Never infer portability from a single GPU.

[Extra checks on layers 1, 14 and 29](../../results/trellis-amd/smol-hip-other-layers.json)
compare 124,416 distinct blocks on new seeded Grams. The clean build matched
resident Vulkan on all nine matrices, 100 trials each. The strict comparison
against the older host-feedback path **fails** on three scales, one FP16
step each, with zero differing symbol streams. Both resident backends
show this difference. Instrumenting the target before the Vulkan beam
found the first discrepancies at the following zero-based coordinates.

| Down layer | Row | Block | Host scale bits | Resident scale bits | Max absolute target delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 0 | 12823 | 12824 | 1.49e-7 |
| 14 | 508 | 14 | 13249 | 13248 | 1.19e-7 |
| 29 | 477 | 0 | 12957 | 12958 | 2.09e-7 |

An earlier diagnostic run also produced an unexplained outlier on layer 1
down (6,784 blocks different from host feedback). It did not recur in the
repeated tests or 100 fresh workspace creations on that matrix. The cause
remains open. Keep the backend experimental pending additional cold-process
checks and investigation. The original host path remains the default.

## Reproduction

Use x64 Developer PowerShell, CMake, Ninja, AMD HIP SDK 6.4 and MSVC 14.51.
The CMake project builds the hybrid Gram DLL and the HIP encoder separately
from the public CLI. Follow the [Vulkan setup](../../docs/validacion-amd/smol-ldlq-matrix.md)
for nano_vulkan.dll, the local patched sibling llama.cpp tree and the
SmolLM2 snapshot. Select the discrete GPU index from hipInfo.exe. On this
host the integrated GPU was device 0.

~~~powershell
$env:PATH = "$env:HIP_PATH/bin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
$src = 'experiments/trellis_hip'
$out = 'build/trellis-hip/cmake'
$vk = 'build/ldlq-check-vk/nano_vulkan.dll'
cmake -S $src -B $out -G Ninja -DHIP_ARCH=gfx1201
cmake --build $out
python -B "$src/check.py" "$out/trellis.dll" $vk
python -B "$src/compare.py" "$out/gram.dll" $vk "$out/trellis.dll" --rounds 12
python -B "$src/other_layers.py" "$out/trellis.dll" $vk
~~~

The last command deliberately exits 1 on any mismatch with either reference.
The preceding matrix checks include both damping policies, invalid Grams,
overflow rejection, zero rows, partial workgroups, reuse, thread ownership
and 65,535 additional seeded blocks.
