# RX 9070 XT hardware profile

Appendix to the [Qwen4 Radeon results](qwen4-radeon.md). We used the
local AU2 build as a reference, separate instrumented builds and isolated
kernel replays on Windows with HIP 7.2.1. The corresponding automatic
prefill code is in [Caldera 34b974a](https://github.com/casanovaalonso/caldera/commit/34b974aca9b96f469eff3a380ab0b5b67aff9e55).
Expert projections accounted for **50–52% of
direct prefill time** on a 4,096-token input. Gate/up alone took 200 ms
on 2.25 and 216 ms on 2.75 across 40 layers. This makes expert projection
the first place to look for further gains.

## Layer 13 replay

We replayed every expert batch for each projection with the captured
routes and activations. On 2.75, H64 and Q4 cover different subsets of
experts. The rows therefore differ in work as well as storage format.

| Pack | Projection | Format | Useful TFLOP/s | VGPRs | Occupancy | Local WMMA issue | L0 misses | L2 misses | GL2C traffic, GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2.25 | Gate/up | H64 | 30.4 | 116 | 46.6% | 19.4% | 11.4% | 1.9% | 68.4 |
| 2.25 | Down | H64 | 34.6 | 116 | 58.7% | 23.0% | 10.4% | 4.1% | 141.3 |
| 2.75 | Gate/up | H64 | 25.6 | 116 | 47.6% | 17.5% | 9.7% | 2.0% | 64.0 |
| 2.75 | Down | H64 | 20.2 | 116 | 50.9% | 16.6% | 6.0% | 4.7% | 99.4 |
| 2.75 | Gate/up | Q4 | 53.2 | 105 | 39.2% | 32.2% | 28.5% | 1.8% | 111.1 |
| 2.75 | Down | Q4 | 66.7 | 100 | 52.9% | 46.6% | 32.8% | 6.0% | 309.5 |

Useful throughput comes from separate HIP event timings without profiling.
It counts two operations per multiply-add and excludes tile padding.
The compiler reported the vector registers used per thread above. All
four kernel variants allocated 120 VGPRs per thread after rounding, with
no reported spills. Gate/up used 64 KiB of shared memory per workgroup
and down used 32 KiB.

Each [Radeon GPU Profiler](https://gpuopen.com/manuals/rgp_manual/events_windows/)
capture matched the control's output hash and expected wave count. Active
time increased by **22–37%** under the capture protocol. Each row has one
hardware capture.

- Occupancy averages resident waves over the 2,048 wave32 slots while at
  least one wave was live. Waiting waves count as resident.
- Local WMMA issue estimates matrix instruction demand on one SIMD in
  shader engine 0. We multiplied its sampled WMMA count by 16 nominal
  cycles and divided by that engine's active cycles. This SIMD saw
  8–44% more instructions of this type than the expected average per SIMD.
  The estimate cannot establish chip-wide matrix utilization.
- Cache miss rates divide total misses by total requests. GL2C traffic
  sums nominal read and write requests at the L2 external interface.
  Caches and compression can change the bytes reaching GDDR6. Complete
  counter intervals covered 98.4–99.8% of active time.

## Roofline and synchronization

Independent microbenchmarks reached 610.81 GB/s on sequential reads and
195.46 TFLOP/s on FP16 matrix operations with FP32 accumulation. The
roofline crossover is about **320 FLOP/byte**. For 2.25 gate/up across
all layers, counting each tensor once gives 334 FLOP/byte. Counting
repeated activation requests across 64 output blocks gives about 15.5.
Cache reuse determines how much of that demand reaches memory. Neither
estimate establishes a speed ceiling for the packed kernels.

Across 40 routing barriers, gaps on the main GPU stream totaled 9.17 ms
of 560.83 ms on 2.25 and 8.88 ms of 578.98 ms on 2.75. These medians
exclude the first of five passes. The host waited while the GPU completed
queued work. Even the measured gaps include CPU grouping, driver wakeup
and instrumentation, so only part may be recoverable.
