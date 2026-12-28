# Trellis path search and channel scale fitting on Radeon

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

On the 256 routed experts of **Qwen4-35B-A3B Q4_K_M, layer 33**, the
best result compatible with our existing block reader was **19.94%**
relative output error in **9.40 s**. It beat beam width 32 on all 24
development windows. Sushi PAIR1 retained a quality advantage on all 24.
This measures one routed mixture with fixed expert choices. It cannot
establish model perplexity, KL divergence or accuracy relative to BF16.

| Path search | Channel fit | Global L2 | Mean window L2 | HIP seconds | Existing Trellis reader |
|---|---|---:|---:|---:|---|
| Beam 4 | Off | 26.01% | 45.16% | 3.32 | Yes |
| Beam 4 | On | 23.70% | 44.40% | 4.74 | Yes |
| Beam 32 | Off | 22.37% | 39.32% | 9.12 | Yes |
| Viterbi, zero start | Off | 22.06% | 38.41% | 7.91 | Yes |
| Viterbi, zero start | On | 19.94% | 37.71% | 9.40 | Yes |
| Viterbi, circular | Off | 21.19% | 36.95% | 13.60 | No |
| Viterbi, circular | On | 19.04% | 36.23% | 15.10 | No |
| Sushi PAIR1 | Native recipe | 15.07% | 30.13% | 91.74 | No |

Each Trellis arm uses 216 MiB for 768 matrices (805,306,368 weights).
PAIR1 uses 219.75 MiB including side vectors. The PAIR1 time is one
prior run of our shape-specific HIP port, verified against the hybrid
payload. It does not measure upstream Caldera on another platform.
Trellis times are medians of three warm sums of preparation and encoding
calls in batches of 16 experts on an RX 9070 XT. They include transfers.
GGUF unpacking and activation moment computation took another 17.48 s
on the host for the zero-start fit. Timing excludes that work, trace
capture and scoring. These figures do not measure inference throughput.

[Raw measurements](../../results/trellis-amd/qwen4-layer33-viterbi.json)
are paired with the [beam controls](../../results/trellis-amd/qwen4-layer33-widths.json)
and [PAIR1 device run](../../results/trellis-amd/qwen4-layer33-device.json).
The calibration split contains 16,384 tokens. The 6,144 development
tokens have been reused across experiments.

## What moved the result

Global relative L2 divides the norm of the concatenated residual by the
norm of the reference. The second metric averages 24 ratios with equal
weight. The six math windows carry 87.56% of the reference energy.
Adding the fit to zero-start Viterbi lowered error on **9 windows and
raised it on 15**. Mean math error fell from 21.69% to 18.75%. The
other three source means each rose by less than 0.10 percentage points.
The gain is therefore sensitive to the evaluation mix. The combination
still beats beam 32 on every window. Neither the 15% local error target
nor a consistent advantage from fitting alone has been demonstrated.
The public converter and default search are unchanged.

## Algorithm and checks

* The zero-start search evaluates all 4,096 levels at each step. Two
  histories with the same last five symbols have identical future
  transitions, so HIP retains 1,024 costs and two traceback bits per
  survivor. It minimizes the diagonal FP32 recurrence at each fixed RMS
  seed (0.8, 1.0, 1.2). The subsequent fitted FP16 scale, LDLQ feedback
  and whole routed output have no joint optimality guarantee.
* The circular experiment estimates a boundary state from a half-block
  offset pass. A second pass starts and ends at that state. It searches
  exactly conditional on the boundary, which is itself a heuristic.
  The first five positions need the previous symbols from the block
  tail. The standard pack interface rejects this mode. Never label
  circular payloads as ordinary Trellis GGUF blocks.
* For each row, let w denote the source and q the decoded weights.
  Given H = XᵀX + 0.05 tr(XᵀX) I / n, the continuous optimum for
  ||(w − gq) L||² with LLᵀ = H is
  g = clip((w H qᵀ)/(q H qᵀ), 0.8, 1.2). A zero denominator uses 1.
  The normalization by sample count cancels. HIP reuses the rotated
  Cholesky factor, accumulates the projections in FP32 and dot products
  in FP64, then rounds the adjusted block scales to FP16. Rounding
  can change the optimum. The 128 code bits in each block stay fixed.
* The CPU activation-space check took 31.49 s extra and gave 19.9363804%
  versus 19.9363806% for HIP. The scale payloads differ. The two
  implementations use different floating-point reductions. The HIP
  memory optimization aligns the triangular reads across 128 lanes and
  consumes the zero upper triangle. Median time fell from 14.19 to
  9.40 s for the fitted zero-start variant. The complete payload hashes
  were unchanged for all three fitted searches.
* The independent CPU path oracle keeps 4,096 costs and full parent IDs.
  The tests compare all four packed words per seed, including ties,
  zero and random inputs. The layer runner requires identical repeated
  payloads and checks every code against the unfitted control before
  writing results. In-memory runs retain hashes and measurements only.

## Reproduction

Use the [layer setup](QWEN_LAYER.md) with the local capture and GGUF,
the HIP SDK, MSVC developer shell and a Python environment with PyTorch
for the CPU folding helper. Choose a fresh build directory. The report
checks source files and the original width-4 hash. Use the same input
capture and BLAS settings as in the paired controls.

```powershell
$base = 'build/trellis-reproduce'
$common = @('--model', $env:QWEN_GGUF, '--trace', "$trace/33.f32")
& $py -B "$src/check_qwen_layer.py"
& $py -B "$src/check_refit.py"
foreach ($id in 'off','reset','circular') {
    $search = if ($id -eq 'off') { 'beam' } else { $id }
    $folder = if ($id -eq 'off') { 'w4' } else { $id }
    $stem = if ($id -eq 'off') { 'our-layer' } else { "our-layer-$id" }
    $extra = @()
    if ($id -eq 'circular') { $extra = @('--circular') }
    $control = "$base/qwen33-$folder"
    foreach ($prefix in 'vit','fast') {
        $dir = "$base/$prefix-$id"
        cmake -S $src -B $dir -G Ninja "-DTRELLIS_VITERBI=$id"
        cmake --build $dir --target trellis_tiled
        $dll = "$dir/trellis_tiled.dll"
        $run = @('--dll',$dll,'--mode','our','--search',$search,'--caldera','build/stq-cpu/caldera')
        if ($prefix -eq 'vit') {
            if ($id -ne 'off') { & $py -B "$src/check_viterbi.py" $dll @extra }
            & $py -B "$src/qwen_layer.py" @common @run --out $control
        } else {
            & $py -B "$src/check_hip_refit.py" $dll @extra
            & $py -B "$src/qwen_layer.py" @common @run --out "$base/qwen33-fast-$id" `
                --refit --in-memory --control "$control/$stem.bin"
        }
    }
}
& $py -B "$src/qwen_refit.py" @common --out "$base/qwen33-reset"
& $py -B "$src/qwen_viterbi.py" --root $base --model $env:QWEN_GGUF `
    --trace-dir $trace --output "$base/report.json"
```

The two build directories separate baseline and fitted DLL provenance.
The optional `--compare-prior` switch additionally requires the original
pre-optimization DLLs in `refit-*` and measurements in `qwen33-{off,reset,circular}`.
These local artifacts are omitted from the repository. The published
report includes their hashes and timings. For a separate unmodified
payload replay, build all three modes under `vit-final-<id>` and run
`replay_viterbi.py` with the same model, trace and build root.
