# Profiling HIP on Radeon RX 9070 XT under Windows

> Historical instructions. Use the [archived checkout](../../docs/legacy-experiments.md) at `0e77b86` for the scripts on this page.

The most useful finding was that the search kernel can already fill all
16 wave slots per SIMD. The occupancy estimate from HIP 6.4 was too
conservative for this case. Change the launch geometry only after measuring
both the time and the work completed.

## Three different measurements

1. **Capacity.** The HIP 6 libraries estimated 50% occupancy for search
   with 256 threads and 16 KiB of LDS. AMD's [RDNA 4 ISA guide](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf)
   describes 128 KiB of LDS per workgroup processor. A per-group limit
   of 64 KiB does not imply a 64 KiB pool for the entire processor.
   In a separate HIP 7.2 build, Radeon GPU Profiler (RGP) reported 16/16
   wave slots, 64 vector registers (72 allocated) and 16,384 LDS bytes.
   That capacity is consistent with eight 256-thread groups per WGP.
2. **Observed lifetime overlap.** The [hardware capture](../../results/trellis-amd/ember-rgp.json)
   contains one search event and one driver barrier. The search took
   360.593 microseconds. The 3,072 wave32 instances averaged 177.648
   microseconds from launch to completion. The estimated mean occupancy
   over that event is 3,072 × 177.648 / (2,048 × 360.593) = **73.90%**.
   The 2,048 slots come from 32 WGPs × 4 SIMDs × 16 slots. The occupancy
   graph rises to near capacity and falls during the tail. The application
   summary includes idle time around a single captured dispatch, so its
   CPU-bound classification cannot characterize the whole encoder.
3. **Bandwidth.** A separate copy sweep measured up to **559.82 GB/s**
   effective wall throughput against the [640 GB/s nameplate rate](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html).
   Requested reads plus writes divided by time give effective bandwidth.
   Cache behavior and the memory controllers determine physical traffic.
   Occupancy and bandwidth have different denominators.

## What was running

The input was the first routed layer's 32 down projections from the
[Ember captures](MULTI.md). The [isolated search](SEARCH.md) uses rotated
weights, a unit diagonal and three candidate scales. No calibration,
factorization or inference was included in this capture. The trace used
a native test process with the same HIP 7 DLL as the subsequent verified
replay. The executable was adapted to check its final result against the
frozen trial and packed hashes. The report distinguishes that replay
from the original capture. The raw trace stays under build because it
contains device metadata and compiled code.

A [second automatic capture](../../results/trellis-amd/ember-rgp-repeat.json)
with the checked executable completed and reproduced both final hashes.
It contains 445 samples and a much larger aggregate write count than the
first trace. Its event boundaries have not been independently matched in
the viewer. It verifies the collection workflow only. Do not pool the
counter series or assume that a fixed dispatch index isolates identical
traffic across captures.

The AMD panel saved four SQTT streams, 340 SPM samples and 31 derived
counter records. The derived LDS bank conflict counter was zero throughout.
Summed memory unit stalled cycles divided by summed GPU busy cycles were
20,131 / 958,541, about 2.1% over the capture. There are short spikes.
The samples include the edges of the capture. The instruction view covered
24 of 3,072 waves on shader engine 0. Of 726,144 instruction hits, 690,840
were vector ALU instructions. Counts do not give cycle shares or prove
a compute bottleneck. Prioritize a comparison of the dependent survivor
selection instructions and the partially filled tail before changing
table precision. Retain the FP32 table while exactness is required.

## Measuring without the profiler

The optional wave timeline samples wall_clock64 at search entry and after
issuing the trial writes. Disassembly of both specializations contains
two MSG_RTN_GET_REALTIME reads. A sweep of half-open intervals counts
simultaneously live waves across the device. It includes stalls and omits
the final write drain. It is not a hardware counter. Only waves with
valid rows report an end, which matters for 384-thread groups. The probe
requires whole wave32 rows, zeroes the observation buffer before use,
and rejects missing intervals and peaks above the physical slot limit.

The probe changes register use. In the HIP 6 baseline the LDS and direct
kernels used 65 and 64 registers. With timestamps they used 92 and 97.
Use the separate plain DLL for speed. The metadata and timing for every
case are available for the [SDK](../../results/trellis-amd/ember-waves-sdk.json)
and [system runtime](../../results/trellis-amd/ember-waves-system.json).
On all three individual layers the LDS 256 variant hit 2,048 simultaneous
intervals in 211 of 216 SDK dispatches and 213 of 216 system dispatches.
The median time-averaged overlap was 71.8% with both runtimes.

The following sweep groups the first one, two or three layers in a single
isolated search. Each layer's exact candidate and packed hashes are checked
individually. Each number is the median of the time-averaged overlap per
dispatch. The three experiments use nested subsets of real weights.
Different subsets and clock variation limit timing comparisons.

| Routed experts | SDK gate/up | SDK down | System gate/up | System down |
|---:|---:|---:|---:|---:|
| 32 | 71.3% | 71.9% | 71.9% | 71.9% |
| 64 | 82.6% | 82.5% | 82.5% | 82.2% |
| 96 | 86.3% | 86.4% | 86.5% | 86.5% |

With 32 experts, 1,024 rows and three trials, each dispatch has 3,072
waves. More work can amortize the ramp and tail. The fraction at exactly
full occupancy can still fall. There is no guarantee that the largest
batch runs fastest. The production-style LDLQ workspace remains limited
to 32 experts per slot. The 96-expert limit applies only to the probe.

## Memory exercise

The [SDK](../../results/trellis-amd/bandwidth-sdk.json) and
[system](../../results/trellis-amd/bandwidth-system.json) sweeps compare
12 coalesced copy kernels and hipMemcpyAsync. Each uses four disjoint
128 MiB copies, two warmups and eleven shuffled rounds. Every source
and destination word is checked after every sample. Destination words
start complemented. The best median wall rates on initial and repeat
runs were 558.11 and 557.76 GB/s for SDK and 559.82 and 558.40 GB/s
for system. The highest event rate was 593.90 GB/s. Cross-runtime event
times differed even where wall rates agreed. The best configuration
varied, and eight-way unrolling generally hurt. Keep the existing
library copy in the encoder. Reuse this test for new drivers and cards.

## Reproduce the HIP 6 experiments

In an x64 Developer PowerShell, use the [project environment](README.md)
and the three verified captures. Select the discrete device by its local
index. These commands create new builds. The workload is serialized.

~~~powershell
$src = 'experiments/trellis_hip'
$b = 'build/trellis-hip'
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
cmake -S $src -B "$b/wave-span" -G Ninja -DTRELLIS_SEARCH_PROBE=ON -DTRELLIS_WAVE_TIMELINE=ON -DTRELLIS_SOLVE_ROWS=OFF
cmake -S $src -B "$b/wave-plain" -G Ninja -DTRELLIS_SEARCH_PROBE=ON -DTRELLIS_SOLVE_ROWS=OFF
cmake -S $src -B "$b/memlab" -G Ninja -DTRELLIS_BANDWIDTH=ON
cmake --build "$b/wave-span" --target trellis_tiled
cmake --build "$b/wave-plain" --target trellis_tiled
cmake --build "$b/memlab" --target bandwidth
foreach ($rt in 'sdk','system') {
    python -B "$src/wave_trace.py" --dll "$b/wave-span/trellis_tiled.dll" --plain "$b/wave-plain/trellis_tiled.dll" --runtime $rt > "$b/waves-run-$rt.json"
    python -B "$src/bandwidth.py" --dll "$b/memlab/bandwidth.dll" --runtime $rt --out "$b/memory-run-$rt.json"
}
~~~

## Capture with HIP 7.2 and AMD RDTS

Use a fresh x64 Developer PowerShell with HIP_PATH pointing at the matching
7.2 SDK. Confirm the GPU name with hipInfo. On this host the SDK 7 runtime
exposes the discrete device without HIP_VISIBLE_DEVICES. The SDK runtime
file version was 10.0.3581.0. A system HIP 7 launch failed with an invalid
kernel file. The previous manual HIP 6 capture crashed. Keep the runtimes
isolated and avoid manual HIP 6 collection with this setup.

~~~powershell
$src = 'experiments/trellis_hip'
$d = 'build/trellis-hip/wave7'
$env:PATH = "$env:HIP_PATH/bin;$env:HIP_PATH/lib/llvm/bin;$env:PATH"
$env:PYTHONPATH = 'tools;tests/reference;experiments/ldlq_fp64'
cmake -S $src -B $d -G Ninja -DTRELLIS_SEARCH_PROBE=ON -DTRELLIS_SOLVE_ROWS=OFF
cmake --build $d --target ember_trace
Copy-Item -LiteralPath "$env:HIP_PATH/bin/amdhip64_7.dll" -Destination $d
python -B "$src/profile_ember.py" $d
~~~

After the hash check, launch the [AMD panel CLI](https://gpuopen.com/manuals/rdp_manual/radeon_developer_panel_cli/)
from another terminal at the repository root, with the portable RDTS
directory on PATH. Wait for the process filter to become active.

~~~powershell
RadeonDeveloperPanelCLI.exe --mode profiling --process ember_trace --rgp-auto-capture dispatch:24:1 --rgp-instruction-tracing --rgp-counter-collection --verbose -o "$pwd/build/trellis-hip/search-capture.rgp"
~~~

Repeat the Python command in the first terminal. RDP temporarily selects
peak clocks and should report their restoration. Open the saved file in
Radeon GPU Profiler. Under Events choose Event timing and select the
search event. Confirm the kernel name, wave count and group size before
interpreting the trace. Dispatch numbers include setup kernels and may
change across builds. Pipeline state shows the average wave duration and
theoretical occupancy. Instruction timing is a sample. The local reader
below handles uncompressed DerivedSpmCtr v1 in RDF v3 as observed in
this build. Verify new formats against RGP before using them.

~~~powershell
python -B "$src/rgp_counters.py" build/trellis-hip/search-capture.rgp > build/trellis-hip/counters.json
~~~
