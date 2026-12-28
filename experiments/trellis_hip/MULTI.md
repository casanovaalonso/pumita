# Three Ember MoE layers on Radeon RX 9070 XT

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

The test replays the same 262,144 calibration tokens through a truncated
Ember prefix. The model has no LM head and stops at the third routed FFN
input. Blocks 1–3 contribute 96 routed experts, 288 projections and 192
distinct moments. Gate and up share their input statistic within an expert.
No shared experts, generation, perplexity or end-to-end testing are involved.

## What matches

The first ordinary capture matched the archived count vector but missed
the historical statistics hash at block 2. We stopped that run. Repeated
captures with PyTorch deterministic algorithms reproduced each other.
All three count vectors match the archive. Only block 1 also matches the
archived statistics hash. The cause of the historical differences in the
later blocks is unresolved. The [reference report](../../results/trellis-amd/ember-multi.json)
keeps both sets of hashes. Never substitute a later capture for the archive.

Each layer was first encoded separately with the previous HIP pipeline.
The test compares SHA-256 of every layer's contiguous packed array and FP64
lower triangle against that reference. Block 1 also has the earlier moments
control. Each timed configuration has a separate full factor check, followed
by packed checks after every replay. The [optimized profile](../../results/trellis-amd/ember-multi-after.json)
and [live handoff](../../results/trellis-amd/ember-direct.json) matched all
192 lower factors and all 2,359,296 packed blocks on these same inputs.

## Kernel measurements

HIP events captured eight one-stream replays per layer. Reported values
are medians across the three within-layer medians in ms. Event overhead
and dispatch gaps are included. Timed comparisons below use uninstrumented
builds. Search now selects the four possible parents explicitly and uses
256 threads per group to share the 4,096 levels. LDLQ feedback reuses each
coefficient across four rows while keeping each row's FMA order. Other
row counts fall back to one row if they are not divisible by four.

| Per layer | Previous gate/up | New gate/up | Previous down | New down |
|---|---:|---:|---:|---:|
| Feedback | 27.30 | 6.15 | 1.55 | 0.73 |
| Search | 20.49 | 7.99 | 5.17 | 3.33 |
| Cholesky solve | 17.16 | 17.34 | 4.17 | 4.49 |
| Cholesky update | 16.01 | 15.83 | 1.98 | 1.98 |

HIP reported 81 to 65 registers per search thread and 96 to zero bytes
of private memory per thread. The active block limit remained four. With
128 then 256 threads and a 2,048-thread limit, the theoretical occupancy
went from 25% to 50%. The [128 MiB transfer probe](../../results/trellis-amd/ember-transfer.json)
measured 15.89 GB/s host to device and 224.67 GB/s device to device,
using payload bytes per wall second. Physical occupancy and DRAM counters
were unavailable. These figures cannot establish hardware saturation.

## Scheduling and paired comparison

The planner reserves workspace per stream before grouping consecutive
independent layers. It checks free memory again before each new window,
reduces stream count when needed and bounds the number of active slots
by the number of chunks. Replays use independent device scratch and pinned
output buffers per stream. The benchmark fits all 96 experts in one window.

The [previous](../../results/trellis-amd/ember-streams-before.json) and
[optimized](../../results/trellis-amd/ember-streams-after.json) sweeps use
six chunks of 16 experts, 16 rotating and reversed rounds. Times are
medians in ms for the full three-layer workload with resident inputs.

| Streams | Previous gate/up | New gate/up | Previous down | New down |
|---:|---:|---:|---:|---:|
| 1 | 301.10 | 201.58 | 58.28 | 52.60 |
| 2 | 281.37 | 179.76 | 48.91 | 42.10 |
| 3 | 274.99 | 173.15 | 48.71 | 41.72 |
| 4 | 268.41 | 175.42 | 49.49 | 42.67 |

The [separate paired test](../../results/trellis-amd/ember-multi-speed.json)
fixed both builds at three streams. Gate/up took 275.04 vs 175.29 ms
and down took 48.50 vs 43.25 ms. Each improved in 16/16 pairs. These
measurements include moment normalization, factorization, encoding and
blocking packed readback. They exclude loading, bank creation, capture,
schedule construction and verification. The best setting may change with
shape and hardware. Reuse measured settings for repeated work.

## Direct capture

The SDK 6.4 and PyTorch ROCm 7.2 runs use separate processes and matching
DLLs. The latter waits for the current producer stream and copies FP32
moments and weights directly into owned GPU storage. This is a device copy,
not zero-copy sharing. Counts pass through the CPU. The callback runs before
the capture's diagnostic host copies to verify the historical-format hashes.
Those checks still transfer data. Bank setup includes initialization and
validation and is excluded from resident timing.
In the final direct check the first bank took 339.91 ms to set up and
the second took 8.78 ms. These are single observations on different
shapes, including cold initialization on the first call.

## Replay on Windows

Start with the [existing environment](README.md#reproduction), verified
Ember source, weights and fit windows. Use distinct build directories.
The scalar control reconstructs the earlier kernel choices. Saved reports
record the actual DLL hashes used before and after the optimization.

~~~powershell
# PyTorch process, using its own device visibility
Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:PYTHONPATH = '.;tests/reference'
python -B "$src/ember_prefixes.py" --deterministic

# SDK 6.4, select the discrete device on this host
$env:HIP_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
$base = 'build/trellis-hip'
foreach ($name in 'multi','multi-fast','trace','multi-profile') {
    $control = if ($name -in 'multi','trace') { 'ON' } else { 'OFF' }
    $events = if ($name -in 'trace','multi-profile') { 'ON' } else { 'OFF' }
    cmake -S $src -B "$base/$name" -G Ninja -DTRELLIS_SCALAR_CONTROL=$control -DTRELLIS_PROFILE=$events -DTRELLIS_SOLVE_ROWS=OFF
    cmake --build "$base/$name" --target trellis_tiled
}
python -B "$src/transfer_probe.py"
python -B "$src/ember_multi.py" --dll "$base/multi/trellis_tiled.dll"
python -B "$src/compare_layers.py"
python -B "$src/compare_layers.py" --candidate "$base/multi-fast/trellis_tiled.dll"
python -B "$src/compare_layers.py" --dll "$base/multi-fast/trellis_tiled.dll"
python -B "$src/ember_multi.py" --dll "$base/multi-fast/trellis_tiled.dll" --trace "$base/multi-profile/trellis_tiled.dll"
~~~

For the direct replay open a fresh x64 Developer PowerShell, select the
PyTorch environment, set HIP_PATH to its matching ROCm 7.2 SDK root and
leave HIP_VISIBLE_DEVICES unset on this host.

~~~powershell
$src = 'experiments/trellis_hip'
$env:PATH = "$env:HIP_PATH/bin;$env:HIP_PATH/lib/llvm/bin;$env:PATH"
$env:PYTHONPATH = '.;tools;tests/reference;experiments/ldlq_fp64'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
cmake -S $src -B build/trellis-hip/torch -G Ninja
cmake --build build/trellis-hip/torch --target trellis_tiled
python -B "$src/direct_ember.py"
~~~
