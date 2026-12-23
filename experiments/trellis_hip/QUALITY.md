# Closed paths and changes of basis on Qwen4

On three isolated Qwen4-35B-A3B expert banks, **circular Viterbi with
adaptive damping and block scoring** lowered equal-window relative L2
from 31.20% to 29.88%. A further scale refinement reached 29.62%.
Both circular arms improved every layer-window pair against the best
previous reset control (30.99%). Neither can use the current GGUF
reader. These measurements do not establish model perplexity, KL,
generation performance or quality relative to BF16.

[Recorded runs, per-window errors and paired comparisons](../../results/trellis-amd/qwen4-quality.json)
· [Frozen controls](../../results/trellis-amd/qwen4-three-layers.json)

## How to read the experiment

The reference is the Q4_K_M sum of routed experts under **fixed** top-eight
routing. Calibration used the same 16,384 tokens as the [previous study](THREE_LAYERS.md).
Each of the 48 development windows contains 256 tokens and appears in
all three layers. The first two rows below are frozen controls from that
study. Each new Trellis arm uses the same adaptive regularization and
full-block Cholesky scoring as `adaptive_rank`. We ran the last arm after
seeing the first circular results. These are exploratory experiments.


| Arm | Layer 3 | Layer 18 | Layer 33 | Mean | Wins / 144 | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| `adaptive_rank` | 27.55% | 30.66% | 35.37% | 31.20% | — | 10.79 |
| `adaptive_both` | 27.34% | 30.47% | 35.16% | 30.99% | 135 | 18.34 |
| `input` | 27.33% | 30.49% | 35.10% | 30.97% | 129 | 29.71 |
| `output` | 27.55% | 30.76% | 35.52% | 31.28% | 46 | 10.97 |
| `dual` | 27.33% | 30.58% | 35.32% | 31.08% | 114 | 29.42 |
| `balance` | 27.56% | 30.67% | 35.35% | 31.19% | 65 | 12.54 |
| `circular` | 26.35% | 29.38% | 33.93% | 29.88% | 144 | 15.62 |
| `refined` | 26.09% | 29.10% | 33.66% | 29.62% | 144 | 27.92 |

Wins are against `adaptive_rank`. Seconds are the median across layers
of one timed sum per bank, including method-specific host transformations,
HIP preparation and packing. Capture, GGUF unpacking, initial raw moment
construction, repeat checks and scoring are excluded. The input butterfly
and moment transformation currently take about 19 s on the CPU. The
Q4_K_M baseline has mixed tensor types. The down projection of layer 3
is Q6_K. We use 216 MiB per bank for 805,306,368 weights.

The paired mean difference from reset with one search per seed to the
corresponding circular treatment was −1.312 percentage points (descriptive
95% interval −1.354 to −1.272). Refining the circular paths improved
132/144 pairs by 0.268 points on average across all pairs. The balance
change saved 0.003 points with an interval spanning zero. Output-only
rotation worsened mean error. Intervals use the previous text-stratified
procedure with 10,000 resamples. They exclude selection and model uncertainty.

### Matched Sushi comparison on layer 33 only

| Arm | Mean window L2 | Global L2 | Wins against PAIR1 / 48 | Quantizer calls (s) |
|---|---:|---:|---:|---:|
| Adaptive rank | 35.37% | 11.57% | 3 | 10.91 |
| Circular | 33.93% | 10.88% | 12 | 15.45 |
| Refined circular | 33.66% | 10.34% | 15 | 27.76 |
| Sushi PAIR1 | 33.24% | 7.84% | — | 91.74 |

One math window carries 87.29% of the reference energy. Sushi wins
on both aggregates. Its PAIR1 side vectors bring the budget to 219.75 MiB
(2.2890625 bpw). This comparison reuses the [timed local HIP port](QWEN_WIDTHS.md)
and rescores its verified bytes on the 48 windows. Times in this second
table cover quantizer calls alone. Batch sizes and measurement dates
differ. The 24-window scores in earlier reports belong to a different split.

### What changes in the encoder and the reader

* **Input.** The signed, interleaved H64 in `rotate_weights` already
  applies the diagonal sign matrix D. Precompose the input with F = D B D,
  where B is a normalized two-point butterfly between group b and
  b + width/128. D F = B D. The six remaining butterflies give the
  desired signed H128 up to a row permutation. `input_basis.py` maps
  (W, G) to (W F, F G F) before encoding. The scorer multiplies decoded
  weights by F again. The dense Walsh oracle checks the ordering.
* **Output.** The existing HIP H128 output transform mixes 128 rows.
  Undo it before the gate nonlinearity. **Dual** applies both changes.
* **Balance.** Multiply row j of up by a positive s and divide column j of
  down by s. Their product in the gated function is unchanged before
  quantization. Choose s as the square root of the ratio of the down
  column RMS to the up row RMS, clipped to [0.25, 4], or 1 for a zero norm.
  The down input moment becomes S G S. Preserve the identity prior for
  the unseen expert. The scales are folded into the targets, so there is
  no side vector. This is a local alternative to spending bits on scales.
* **Circular.** The existing approximate closed Viterbi search first
  estimates a boundary and then solves for the pinned boundary.
  `rerank.hpp` and `study_decode.cpp` now agree on the first five
  reconstructed levels by starting with the last five symbols. Only
  the initial window changes. Every downstream LDLQ target may change.
  Search still uses diagonal costs, followed by full-block scoring of
  the proposed paths. **Refined** repeats the search at the fitted FP16
  scale and keeps the lower-scoring candidate for each seed.

Input, output, dual and both circular arms need different decoder
semantics. Never mark their bytes as ordinary Trellis GGUF blocks.
All six arms keep 18 bytes per 64 weights. Only balance could be read by
the existing decoder unchanged. Public defaults are untouched.

## Reproduction on a local capture

Use the [three-layer setup](THREE_LAYERS.md#reproduce-the-study), including
the x64 developer shell, HIP SDK, Python paths, model and private traces.
The commands below use the original trace directory. For a replay, set
`$prior` and pass `--fresh "$prior/fresh"` as well. Choose a new `$b`
to avoid overwriting runs. The previous `device-rank` build uses reset,
reranking on and refinement off. `study_decode.dll` must export the ABI
needed by the suite. A newer build can change DLL hashes. Recompare
payloads, reference hashes and metrics after rebuilding.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$src = 'experiments/trellis_hip'
$b = 'build/trellis-hip/qwen-quality-replay'
$prior = 'build/trellis-hip/qwen-three'
$py = '.venv-agent/Scripts/python.exe'
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '1'
$env:QWEN_DECODE = "$prior/study_decode.dll"
$common = @('--model', $env:QWEN_GGUF, '--out', "$b/runs", '--fresh', "$prior/fresh")
foreach ($check in 'basis','balance','quality','quality_report','three','three_report') {
    & $py -B "$src/check_$check.py"
}
& $py -B "$src/qwen_quality.py" @common --suite basis --encoder "$prior/device-rank"
foreach ($name in 'circular','refined') {
    $refine = if ($name -eq 'refined') { 'ON' } else { 'OFF' }
    cmake -S $src -B "$b/$name" -G Ninja -DTRELLIS_VITERBI=circular `
        -DTRELLIS_RERANK=ON "-DTRELLIS_REFINE=$refine"
    cmake --build "$b/$name" --target trellis_tiled study_decode
    $env:QWEN_DECODE = "$b/$name/study_decode.dll"
    $flags = @()
    if ($refine -eq 'ON') { $flags += '--refine' }
    & $py -B "$src/check_circular_rank.py" --dll "$b/$name/trellis_tiled.dll" `
        --decoder $env:QWEN_DECODE @flags
    & $py -B "$src/qwen_quality.py" @common --suite $name --encoder "$b/$name"
}
$env:PYTHONPATH += ';build/stq-cpu/caldera'
& $py -B "$src/qwen_quality.py" @common --suite pair1 `
    --pair build/trellis-hip/qwen33/stq-layer.bin
& $py -B "$src/quality_report.py" --runs "$b/runs" --basis "$prior/device-rank" `
    --basis-decoder "$prior/study_decode.dll" --circular "$b/circular" `
    --refined "$b/refined" --sushi "$b/runs/sushi-33-fresh.json" --out "$b/report.json"
```

The last CPU comparison requires the archived [Sushi PAIR1 layer](QWEN_LAYER.md)
and Caldera decoder. Its digest is pinned. Each report checks the original
source tensors, reference output, routing, window metrics and byte budget.
The full captures, model, tools and packed banks are local artifacts.
No quantized checkpoint is written.
