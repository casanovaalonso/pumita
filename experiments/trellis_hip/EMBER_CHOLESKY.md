# FP64 Cholesky on 96 Ember experts

The experimental HIP tiled encoder now defaults to the row solve on fresh
gfx1201 builds. Set TRELLIS_SOLVE_ROWS explicitly to switch an existing
CMake cache. Other targets and the historical scalar control start with
the old implementation. The public converter is unchanged.

## Why this worked

The previous triangular solve used one wave for one row. Only the lane
at the current pivot performed the division, and fewer lanes had work
after each pivot. The replacement assigns one row to each of the 32 lanes.
A wave reads 32 adjacent rows of a column, and every lane keeps its own
32 residuals in registers. Wave shuffles broadcast diagonal-tile elements.
All lanes can divide independently. The FP64 divisions and fused
multiply-adds within each row occur in the same order as before.

A separate update experiment gave each thread eight outputs in a 2 by 4
tile. On these inputs, update time was flat or worse. It remains optional
through TRELLIS_UPDATE_REUSE. The solve and update can be tested independently.

## Results

The [raw observations](../../results/trellis-amd/ember-cholesky.json)
include four event-instrumented builds. Each arm checked the same input,
FP64 lower and packed SHA-256 values as the [three-layer control](MULTI.md).
Each shape and layer had one factor snapshot and eight timed packed checks.
These are calibrated matrix replays using the stored moments. No language
model inference, evaluation or conversion took place.

| Stage, ms per layer | Control gate/up | Row solve gate/up | Control down | Row solve down |
|---|---:|---:|---:|---:|
| Panel | 1.036 | 1.123 | 0.525 | 0.525 |
| Triangular solve | 17.154 | 1.338 | 4.165 | 0.472 |
| Trailing update | 15.981 | 16.361 | 2.028 | 2.337 |

These are medians of three layer medians. Moving work can change the
following stage's timings. The trailing update is now the largest
measured factorization stage. It took 16.201 ms for gate/up and 2.015 ms
for down with only the alternative update enabled.

Two uninstrumented comparisons used three streams and chunks of 16 experts.
Each arm checked all 192 lower factors and 2,359,296 packed blocks on the
same matrices before timing. Each timed replay rechecked all packed
outputs. The row solve won 16 of 16 pairs in each row. Times include
moment normalization, factorization, feedback, search and packed readback.
Inputs were resident. Setup and verification were outside the timed region.

| Three layers | Control ms | Row solve ms | Time saved |
|---|---:|---:|---:|
| Initial gate/up | 174.73 | 132.46 | 24.2% |
| Initial down | 43.13 | 31.74 | 26.4% |
| Clean default build gate/up | 189.28 | 139.86 | 26.1% |
| Clean default build down | 45.83 | 33.67 | 26.5% |

A separate HIP 7.2 check with the row solve also matched all six archived
factor and packed pairs. The synthetic factor test checked 16 cases, with
maximum relative residual 7.77e-16 rounded up. Validation also covered
bad moments, stale state and recovery. No claims are made about unseen
shapes, other architectures, model quality or end-to-end speed.

## Reproduction

Start from the [three-layer captures and SDK setup](MULTI.md).

~~~powershell
$src = 'experiments/trellis_hip'
$b = 'build/trellis-hip'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
foreach ($i in 0,1,2,3) {
    $solve = if ($i -band 1) { 'ON' } else { 'OFF' }
    $update = if ($i -band 2) { 'ON' } else { 'OFF' }
    cmake -S $src -B "$b/chol-p$i" -G Ninja -DTRELLIS_PROFILE=ON -DTRELLIS_SOLVE_ROWS=$solve -DTRELLIS_UPDATE_REUSE=$update
    cmake --build "$b/chol-p$i" --target trellis_tiled
}
python -B "$src/compare_cholesky.py"
foreach ($i in 0,1) {
    cmake -S $src -B "$b/chol-f$i" -G Ninja -DTRELLIS_SOLVE_ROWS=$i
    cmake --build "$b/chol-f$i" --target trellis_tiled
}
python -B "$src/check_factor.py" "$b/chol-f1/trellis_tiled.dll"
python -B "$src/check_moments.py" "$b/chol-f1/trellis_tiled.dll"
python -B "$src/compare_layers.py" --dll "$b/chol-f0/trellis_tiled.dll" --candidate "$b/chol-f1/trellis_tiled.dll"
~~~
