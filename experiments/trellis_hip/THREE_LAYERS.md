# Qwen4 expert quality at 2.25 bits per weight

**Use adaptive damping and full-block ranking for the next experiment.**
On layers 3, 18 and 33 this lowered mean relative output error from
35.55% to 31.20% in 10.79 seconds per layer for preparation and packing.
Adding a second Viterbi pass gave the lowest mean, 30.99% in 18.34 s.
Both improved every layer-window pair against the original Viterbi
control. The public converter defaults are unchanged.

All **13 variants** use the original zero-start Trellis decoder. All
measurements below compare a routed expert sum with the corresponding
sum from Q4_K_M under fixed top-eight routing. Lower relative L2 is
better. No end-to-end accuracy, perplexity, KL or inference speed was
measured. [Paired results and hashes](../../results/trellis-amd/qwen4-three-layers.json).

### Equal-weight window errors

Each layer column averages 48 new 256-token windows. The next column
averages those three means. Wins count layer-window comparisons against
reset. The 144 observations come from the same 48 documents. The timer
shows median preparation plus encoding seconds across the three layers,
one timed pass per layer. See CPU costs below before comparing methods.

| Arm | Layer 3 | Layer 18 | Layer 33 | Mean | Wins / 144 | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| `reset` | 30.51% | 34.70% | 41.44% | 35.55% | — | 7.85 |
| `gain` | 30.41% | 34.67% | 40.88% | 35.32% | 110 | 9.33 |
| `down` | 30.87% | 35.55% | 42.51% | 36.31% | 7 | 7.94 |
| `rank` | 29.58% | 34.14% | 39.75% | 34.49% | 142 | 10.87 |
| `refine` | 30.43% | 34.60% | 41.34% | 35.46% | 110 | 13.18 |
| `both` | 29.28% | 33.91% | 39.48% | 34.22% | 144 | 18.44 |
| `combined` | 29.66% | 34.77% | 40.52% | 34.98% | 76 | 18.61 |
| `student_gram` | 29.28% | 33.91% | 39.49% | 34.23% | 144 | 18.50 |
| `adaptive` | 28.41% | 31.15% | 37.37% | 32.31% | 137 | 7.87 |
| `joint` | 29.65% | 34.78% | 40.54% | 34.99% | 75 | 18.61 |
| `mixture` | 29.64% | 34.78% | 40.54% | 34.99% | 74 | 18.61 |
| `adaptive_rank` | 27.55% | 30.66% | 35.37% | 31.20% | 144 | 10.79 |
| `adaptive_both` | 27.34% | 30.47% | 35.16% | 30.99% | 144 | 18.34 |

The best mean is 12.84% lower than reset in relative terms. The paired
difference is −4.56 percentage points (descriptive 95% interval −4.71
to −4.44). Relative to adaptive ranking alone, the second pass reduces
mean error by 0.21 points and wins 135 comparisons. This incremental
benefit costs about 7.55 seconds per bank.

### Global relative L2

| Layer | Reset | Gain | Down | Rank | Both | Adaptive | Adaptive rank | Adaptive both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 30.15% | 30.05% | 30.50% | 29.22% | 28.93% | 28.09% | 27.23% | 27.02% |
| 18 | 34.78% | 34.75% | 35.62% | 34.21% | 33.98% | 31.20% | 30.71% | 30.51% |
| 33 | 21.72% | 15.66% | 20.11% | 9.50% | 9.41% | 24.95% | 11.57% | 11.16% |

The late layer illustrates why the choice of metric matters. Adaptive
damping alone improves 41 of 48 windows on layer 33, yet its global
error rises from 21.72% to 24.95%. Adaptive ranking improves both
metrics against reset. Fixed damping with ranking and refinement
still wins on global L2 in that layer. The earlier PAIR1 experiment used
different texts. Its numbers are not a paired comparison here.

### What did not transfer

Down compensation was the first test. It won only 7 of 144 comparisons
against reset. Under the stronger search, the student-moment control
isolated the corrected target. The target alone raised mean error by
0.76 percentage points and won only three comparisons. Under this split
the evidence argues against enabling this correction.

All 767 experts with calibration data accepted the joint scale step.
That step raised mean development error by 0.0048 points relative to
the same payload before fitting. The subsequent mixture update reduced
it by 0.0013 points. The extra CPU work was about 11 seconds to solve
the down targets, 20–22 seconds for joint fitting and 26–28 seconds for
the mixture update per layer. The table charges the last two arms the
same underlying HIP time as combined. We do not recommend these steps
based on this experiment.

### Verification

Device normalization and adaptive damping produced the same SHA-256
as the host-prepared adaptive control for all three 216 MiB payloads.
Median preparation plus packing fell from 18.27 s to 7.87 s for that
control. Table times use the device path. Original host preparation
of weights and raw moments took an additional 16.4–19.1 s per layer
across suites. Some CPU scoring ran concurrently with the next suite.
Use these measurements for orientation rather than precise speed ratios.

The HIP checks matched the independent CPU path and packing oracle on
100 blocks, including 40 high-magnitude cases. Adaptive preparation
matched on four build modes at widths 128, 512 and 2,048. The CPU
decoder was compared with the NumPy reference on both model widths.
The experiment stores hashes and errors, without exporting a model.

## What each comparison measures

All arms store one FP16 scale and 128 code bits per 64 weights. Each
layer has 256 experts, 768 matrices and 805,306,368 weights. Each payload
is 226,492,416 bytes (216 MiB). The GGUF block reader needs no changes.
The input GGUF is already quantized. Gate and up are Q4_K in all three
layers. Down is Q6_K in layer 3 and Q4_K in layers 18 and 33. Use each
layer's own original routed output as the reference.

* **reset** uses [zero-start Viterbi](VITERBI.md) with three scale seeds
  and LDLQ. **gain** applies the earlier scale-only channel fit. Both
  reproduce the original layer-33 payload digests on the same fit data.
* **down** keeps the original gate/up codes. Let Z be the reference
  hidden activations and Q those from the packed gate and up. Before
  coding down, solve for a target T minimizing
  `||Q T' - Z W'||² + λ ||T - W||²` around the source down weights W.
  The solution is `T = W + W [(Q'Q + λI)⁻¹ Q'(Z-Q)]'`.
  We solve the linear system in FP64 with the FP32 moment sums and
  λ = 0.05 tr(Q'Q) / 512. LDLQ uses Q'Q. This is a continuous least
  squares target. Compression and performance on new inputs can undo
  its calibration advantage.
* **rank** still generates paths using the diagonal recurrence. It fits
  and scores each candidate with the full 64-by-64 diagonal block B of
  the Cholesky factor, minimizing `||(target - scale × path) B||²`.
  **refine** runs the diagonal recurrence again from each fitted FP16
  scale. **both** combines the two. All three use FP64 candidate scoring
  and check adjacent representable scales. Comparisons to reset include
  this change in scale rounding. The ranking is exact over the proposed
  candidates only.
* **student_gram** and **combined** share the gate/up codes from
  **both** and use Q'Q for down. The former retains W and the latter
  fits T. This pair isolates the target change. Comparing **down** with
  **reset** measures both the target and the input moments.
* **joint** starts from **combined**. One damped diagonal Gauss–Newton
  step adjusts gate, up and down scales together. The gate derivative
  includes SiLU. Each expert must improve its probability-squared
  weighted training loss after folding and rounding the scales.
  **mixture** then takes one simultaneous down-scale step against the
  residual of the actual top-eight sum. It uses a 1/8 multiplier and
  keeps the new payload only if total routed training loss falls. Both
  preserve all code bits. These are local fits without logit distillation.
* **adaptive** uses the existing experimental ratio
  `min(1, input_width / routed_samples)` times the mean Gram diagonal
  instead of 0.05. This heuristic does not reproduce an independently
  verified upstream damping formula. **adaptive_rank** and
  **adaptive_both** repeat the two block-scoring arms with that ratio.
  These last two comparisons were added after seeing layer 33. The
  separate HIP preparation replay must match the host-normalized
  adaptive control on the complete bank before the report can be built.

## Data and timing

Use the first 64 windows of the previous capture for calibration
(16,384 tokens). Read none of its old 24 development windows during
fitting or scoring. The fresh sample uses 12 documents each from
general text, math, function source and function documentation. Each
window starts from a cleared context and contains the first 256 tokens
of one document. The GGUF tokenizer excludes any shared contiguous
32-token sequence across fresh windows or with any of the original 88.
This checks literal overlap and does not establish semantic independence.

The reference-only capture reads the input at the router. For each
layer recompute fixed top-eight routes and normalized weights once per
split. Score only the routed expert sum. The shared branch, attention,
subsequent layers and logits are outside the comparison. Expert 216 in
layer 18 received no training tokens and five evaluation routes. All
methods use identity moments with a count of one for that expert and
skip the data-driven down and joint fits. The same fallback rule can
yield different paths under different encoders.

Global relative L2 weights squared window errors by reference energy.
The equal-window metric gives each text the same weight. In layer 33,
one math window (zero-based index 29) carries 87.29% of the energy.
We keep it in both metrics. For descriptive 95% intervals, average the
three paired layer differences per text, then resample the 12 documents
within each source with replacement 10,000 times. All layers share the
same text draw. The intervals cover neither model selection nor new
layers or checkpoints.

Times are single sums of 16 batch calls per bank on an RX 9070 XT,
including the first call, preparation, transfers and packing. First-batch
repeat checks are excluded. Shared gate/up work is charged to each arm.
GGUF unpacking, building the original Gram matrices, trace collection and
scoring are excluded. Additional CPU times for the down target, joint fit
and mixture step are incremental. The student Gram control reuses the
combined arm's moments. Its standalone host cost was not measured.
These times are unrelated to inference throughput. The controls from
the earlier width sweep used warm medians and a different evaluation split.

## Reproduce the study

Use the [Windows layer setup](QWEN_LAYER.md) for the HIP SDK, x64
developer shell, Python module paths, GGUF, prior capture and
`HIP_VISIBLE_DEVICES`. Use AVX2, PyArrow and PyTorch in addition to
NumPy and gguf. Set `QWEN_GGUF` to the Q4_K_M input. This replay
requires the private calibration capture and the exact local Parquet
shards in `data/english`. No source text, weights or activation files
are distributed. The original controls use the pinned hashes in
`qwen_three.py`. A different capture, reader or BLAS may change them.

Build `tests/qwen4_capture.cpp` and `tests/moe_logits.cpp` with the
same llama.cpp fork, headers and runtime DLLs as the original capture.
Both use C++20 with llama, ggml, ggml-base and ggml-cpu. Set `$bin` to
the directory containing these executables and their DLLs. The
tokenizer helper runs in vocabulary-only mode. The unmodified reference
model is used to record router inputs only. Never reuse an output
directory for the capture helper, which appends bytes.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$b = 'build/trellis-hip/qwen-three-replay'
$src = 'experiments/trellis_hip'
$py = '.venv-agent/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '1'
$env:GGML_VK_DISABLE_COOPMAT_MAINTENANCE1 = '1'
$env:QWEN_DECODE = "$b/study_decode.dll"
& $py -B "$src/fresh_windows.py" --old build/q4-trace --data data/english `
    --model $env:QWEN_GGUF --out "$b/fresh" --tokenizer "$bin/moe_logits.exe" --runtime $bin
& "$bin/qwen4_capture.exe" $env:QWEN_GGUF "$b/fresh" 48

foreach ($name in 'reset','rank','refine','both') {
    $rank = if ($name -in 'rank','both') { 'ON' } else { 'OFF' }
    $refine = if ($name -in 'refine','both') { 'ON' } else { 'OFF' }
    cmake -S $src -B "$b/$name" -G Ninja -DTRELLIS_VITERBI=reset `
        "-DTRELLIS_RERANK=$rank" "-DTRELLIS_REFINE=$refine"
    cmake --build "$b/$name" --target trellis_tiled
    # The original study used a second build after adding the HIP damping API.
    New-Item -ItemType Directory -Path "$b/device-$name" | Out-Null
    Copy-Item "$b/$name/trellis_tiled.dll" "$b/device-$name/"
}
cmake --build "$b/reset" --target study_decode
Copy-Item "$b/reset/study_decode.dll" "$b/"
& $py -B "$src/check_three.py"
& $py -B "$src/check_local_gain.py"
& $py -B "$src/check_three_report.py"
& $py -B "$src/check_rerank.py" "$b/rank/trellis_tiled.dll" `
    "$b/refine/trellis_tiled.dll" "$b/both/trellis_tiled.dll"
& $py -B "$src/check_adaptive.py" "$b/reset/trellis_tiled.dll" `
    "$b/rank/trellis_tiled.dll" "$b/refine/trellis_tiled.dll" "$b/both/trellis_tiled.dll"
foreach ($suite in 'down','search','device') {
    & $py -B "$src/qwen_three.py" --model $env:QWEN_GGUF --base $b `
        --fresh "$b/fresh" --out "$b/runs" --reset "$b/reset" --suite $suite
}
& $py -B "$src/three_report.py" --root $b --reset "$b/reset" --out "$b/report.json"
```

All fits use calibration data only. The first batch of each distinct
encoder call must reproduce its packed bytes. The result checker binds
the three suites by source banks, routing probabilities, input captures,
reference outputs, DLLs and per-window energies. It also recomputes
both L2 aggregates and checks the exact byte budget. Whole payloads are
held in memory and hashed before release.
