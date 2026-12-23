# Scheduling resident Ember expert matrices

The [timing report](../../results/trellis-amd/ember-pipeline.json) uses the
[block 1 capture](BATCH.md#ember-2b-first-routed-block) on a Radeon RX 9070 XT,
Windows and HIP SDK 6.4. The 32 experts are the entire routed population of
this block. A workgroup is a separate execution unit. With 16 experts and
1,024 rows, a single standard beam dispatch launches 16 × 8 × 3 = 384
workgroups of 128 threads, repeated for each 64-column step. Wave32 describes
the number of lanes in a hardware wave.

## What changed

1. The optional compact Cholesky update maps a linear workgroup index to
   the lower triangle. It eliminates workgroups that returned immediately.
   The measured difference was negligible. The rectangular grid stays on
   by default.
2. The resident bank uploads the captured FP32 moment sums and weights
   once, then reuses immutable device buffers. Every replay still validates,
   normalizes, factors and encodes. Only packed blocks and status flags
   return to the host during timing. A diagnostic replay downloads the
   factors. The capture still comes from disk. A direct handoff from a
   live calibration producer remains future work.
3. Independent nonblocking streams each own their factor, beam scratch,
   and pinned output buffers. Synchronization before slot reuse preserves
   input order. The 64-column steps within a matrix remain sequential.
4. Optional HIP Graphs capture device work per chunk. Counts and pointers
   belong to the immutable bank. Host copies follow each launch on the
   same stream. The scheduler caps capture at eight graphs.
5. The optional wave32 search assigns four lanes per row and compares
   costs with a stable parent and symbol tie break. It preserved output
   but increased time. The standard one-thread-per-row beam remains on.

## Measurements

Median wall time in ms for all 32 experts, 18 timed rounds with rotating
and reversed order. Each arm includes factor preparation, encoding and
blocking output retrieval. Gate and up share a factor and are stacked.
Down is a separate experiment. Loading, bank creation, workspace setup,
tuning, snapshots and comparisons are outside the timer.

| Schedule | Gate + up | Down |
|---|---:|---:|
| Previous HIP, upload on each call | 123.85 | 30.47 |
| Resident 32 | 94.33 | 17.70 |
| Resident 32, compact triangle | 94.34 | 17.80 |
| Resident 16, one stream | 97.51 | 19.54 |
| Resident 16, two streams | 91.30 | 16.45 |
| Resident 16, two streams and graphs | 90.73 | 16.81 |
| Resident 32, graphs | 95.71 | 17.86 |
| Resident 32, cooperative beam | 101.81 | 21.46 |

Two streams of 16 won the short tuning pass for both shapes. The selector
uses median replay time plus setup divided by expected replays. The report
also includes a separate instance of the selected schedule. Graph capture
had mixed effects. These small differences may vary between runs.

Bank creation including validation and upload took 32.05 and 14.29 ms.
Schedule creation for two streams took 47.55 and 28.24 ms. Full tuning
with factor checks took 8.78 and 2.29 seconds. Reuse measurements for
similar jobs on the same device and build. A single conversion may gain
nothing from residency once setup is included.

Both shapes passed the historical HIP SHA-256 checks for all 64 FP64 lower
factors and 786,432 packed blocks for each schedule. Output bytes were
checked after every timed call. This says nothing about perplexity or
inference speed. The previous host-feedback differences are documented
in [the curvature audit](CURVATURE.md).

## Using the scheduler

~~~python
from hip_resident import resident

# Supply one shape at a time. Cache records by device, build, size and shape.
with resident(dll, raw_sums, counts, weights, table) as bank:
    choice, records = bank.tune(repeats=4, expected_replays=20)
    with bank.auto(records, expected_replays=20) as (configuration, replay):
        packed = replay()
~~~

For a one-off job, skip tune and use bank.auto() or a previously measured
profile. The latter is stored under first.tuning or last.tuning in the
report. Each new schedule queries free VRAM and reserves the larger of
512 MiB and 10% of device memory by default. It considers the three
largest fitting divisors up to 32, one or two streams, and optional graphs.
The bank can span multiple batches. If the bank itself cannot fit, split
the input before upload. Graph overhead, pinned host memory and snapshots
are outside the explicit device allocation estimate.

Two streams of 16 require about 924 MiB of workspace plus 256 MiB for
gate/up inputs, or 307 MiB plus 96 MiB for down inputs. These estimates
describe one selected schedule. The benchmark keeps multiple controls open
for interleaving. No hardware utilization counters were measured.

## Replay

Follow the [HIP environment setup](README.md#reproduction) and use the
verified Ember capture in $cache. The original measurements used the
pre-scheduling moments DLL as the upload control. Rebuilding that target
with current sources measures the current synchronous path.

~~~powershell
foreach ($name in 'moments','pipeline','compact','wave') {
    $dir = "build/trellis-hip/$name"
    $compact = if ($name -eq 'compact') { 'ON' } else { 'OFF' }
    $wave = if ($name -eq 'wave') { 'ON' } else { 'OFF' }
    cmake -S $src -B $dir -G Ninja -DTRELLIS_COMPACT=$compact -DTRELLIS_WAVE32=$wave -DTRELLIS_PANEL_256=OFF
    cmake --build $dir --target trellis_tiled
}
python -B "$src/check_pipeline.py" build/trellis-hip/pipeline/trellis_tiled.dll
python -B "$src/check_pipeline.py" build/trellis-hip/wave/trellis_tiled.dll
python -B "$src/compare_pipeline.py" $cache
~~~
