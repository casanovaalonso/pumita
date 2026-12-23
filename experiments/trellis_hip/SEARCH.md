# Ember HIP search and device copies

Follow-up: [hardware capture with HIP 7.2](RADEON.md) succeeded after the
HIP 6 failures below. The newer experiment also measures wave overlap.

## Scope and controls

This experiment isolates the beam search on the RX 9070 XT. It reads the
[three deterministic Ember captures](MULTI.md). The six weight hashes match
the earlier multi-layer profile. Each layer has 32 routed experts, with
gate and up concatenated and down measured separately. Both shapes have
1,024 rows. Their widths are 1,024 and 512 respectively.

The probe rotates every row with the encoder kernel and transposes each
64-column slice into the search layout. It uses unit diagonal weights and
omits feedback, factorization, inference and model conversion. This
changes the search inputs relative to calibrated LDLQ. Compare only
within this experiment. There is no model quality result here.

The original 256-thread shared-memory search from beam.hpp (SHA-256
`3464bead5531bad8f0303a1b5eb99f0941588d00f4f8d95928953d4057f9a9b0`)
was built with a standalone probe wrapper before timing the new variants.
The frozen control stores SHA-256 of all three 24-byte trials per block
(FP32 cost, scale field and path words) and of the 18-byte packed blocks.
The control provides correctness evidence only. Timings compare variants
of a single new DLL. Buffers are filled with 0xff before each replay to
prevent a missing write from inheriting the last result.

Both the [first sweep](../../results/trellis-amd/ember-search.json) and
[repeat](../../results/trellis-amd/ember-search-repeat.json) matched all
six control pairs. Each complete configuration covers 2,359,296 unique
blocks and 7,077,888 trials. The repeat ran after the profiler attempts.

## Timing and selection

Each sweep used four fresh processes in SDK, system, system, SDK order.
The SDK 6.4 runtime file version was 10.0.3652.0 and the Windows system
runtime was 10.0.3661.0. Each process checked the default, warmed all
six variants, then rotated their order over six rounds. The second pair
reversed each ordering. HIP events time 16 or 8 consecutive search launches
including dispatch gaps. Packing, readback, verification, rearrangement
and allocation are excluded. This isolates search with distinct output
storage for every slice. The full encoder reuses scratch across slices.

The table reports the median of three layer medians in milliseconds for
the first sweep. Each layer median uses 12 samples per runtime and variant.
LDS stages the 4,096 FP32 levels in 16 KiB of shared memory. Global reads
the same levels directly through the global memory path.

| Runtime and projection | LDS 256 | LDS 384 | LDS 512 | Global 256 | Global 384 | Global 512 |
|---|---:|---:|---:|---:|---:|---:|
| SDK gate/up | 5.679 | 6.163 | 5.539 | 5.724 | 6.036 | 5.556 |
| SDK down | 2.861 | 3.042 | 2.821 | 2.884 | 3.123 | 2.840 |
| System gate/up | 5.606 | 5.911 | 5.503 | 5.797 | 6.108 | 5.590 |
| System down | 2.787 | 2.946 | 2.734 | 2.803 | 2.974 | 2.743 |

The experimental selector requires at least 3% lower median time on
layers 1 and 2 **in each process** for that runtime. Layer 3 is a separate
check. This engineering threshold was used for both reported sweeps after
an exploratory run showed variability. These are repeated measurements
of the same inputs. They do not establish statistical significance.
All choices retained LDS 256. For example, on system HIP, LDS 512 gate/up
took 5.674 ms on repeat against 5.654 ms for LDS 256. There is insufficient
evidence to switch runtimes or change the default. The opt-in resident
API accepts the selected string through `bank.schedule(32, search=choice)`.
A configuration should be remeasured if the shape, device or runtime changes.

## Occupancy and waits

HIP predicts four resident 256-thread LDS groups out of a 2,048-thread
limit with either runtime. For 512-thread LDS groups the two runtimes
predict two and four respectively. For direct reads at 256 threads the
predictions are four and eight. Changing the runtime changes the estimate
even with identical machine code. A 100% prediction did not translate
to twice the throughput.

The first sweep's median CPU submission and event wait times for LDS 256
were 0.030 and 5.649 ms for SDK gate/up and 0.018 and 2.848 ms for SDK
down. These are host observations around an intentionally blocking
measurement. They cannot identify wave stalls or GPU idle time.

Radeon Developer Panel CLI 1.0.0 from AMD RDTS 2026-12-15 connected to
the native HIP test on Windows. Automatic dispatch capture reported a
configuration failure. Manual single-dispatch capture failed with result
-2 on both runtimes. The diagnostic process reported 0xC0000005 in
amdhip64_6.dll at offsets 0x50b160 (system) and 0x4d1270 (SDK). The panel
reported clock restoration in both cases. No usable RGP trace was
produced. Physical occupancy and instruction-level wait times remain
unknown. Avoid repeating manual profiling with this combination until
the capture failure has been investigated separately.

## Grouped copies

The [transfer sweep](../../results/trellis-amd/ember-copy-sweep.json)
used eight disjoint 128 MiB source/destination pairs, distinct input bytes
per slot, poisoned destinations, one warmup pair and 12 alternating pairs.
Every byte was checked after each sample. Synchronous copies plus a device
wait per copy took 4.711 ms per GiB of payload. Asynchronous copies with
one final event wait took 3.813 ms, winning 12/12 pairs. This combines an
API change with fewer waits. Effective rates of 455.85 and 563.14 GB/s
count one read and one write. They are not physical DRAM counters.

The resident device bank now submits the two device copies together
and waits once before handing ownership back. The previous path already
had one explicit final stream wait. Do not extrapolate the eight-copy
speedup to the two-copy bank. Each HIP 6 runtime verified 1,107,296,256
bytes across six bank copies and exercised schedule creation without
running a schedule. The PyTorch HIP 7 producer and full replay remain
outside this test.

## Reproduction

Use the [Windows build environment](README.md#reproduction) and existing
deterministic inputs. Choose the visible GPU index for your machine.
Use a fresh build directory. Keep the two runtime DLLs in their original
locations. The sweep loads them by absolute path in separate child processes.

~~~powershell
$src = 'experiments/trellis_hip'
$build = 'build/trellis-hip/search-tuning'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
cmake -S $src -B $build -G Ninja -DTRELLIS_SEARCH_PROBE=ON -DTRELLIS_PROFILE=ON
cmake --build $build --target trellis_tiled
python -B "$src/check_search.py"
python -B "$src/check_transfer.py"
python -B "$src/search_tune.py" --dll "$build/trellis_tiled.dll" --reference results/trellis-amd/ember-search.json > "$build/replay.json"
foreach ($rt in 'sdk','system') {
    python -B "$src/check_search_bank.py" --dll "$build/trellis_tiled.dll" --report "$build/replay.json" --runtime $rt
}
python -B "$src/transfer_probe.py" --sweep
~~~
