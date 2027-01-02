# Qwen4-35B-A3B speculative decoding on RX 9070 XT

This historical regression uses an earlier Caldera verifier. For the
released models and draft settings see the [server guide](../../docs/qwen4-mtp.md)
and [Radeon benchmarks](../../docs/qwen4-radeon.md). For natural stopping,
see the [five-task Qwen4-HIP replay](QWEN_LIVE.md).
The fixed-length panel below includes long repetitions. For example, the
first measured 2.75 answer repeats a 21-token sequence 16 times. This makes
the fixed-length results sensitive to draft predictability.

29 December 2026 · Local measurements on Windows 11 x64 (build 26300),
RX 9070 XT (gfx1201, 16 GiB), driver 32.0.32031.5009, 32 GiB host RAM
and HIP 7.2.1. The GPU power limit was not recorded. The [Caldera fork](https://github.com/casanovaalonso/caldera/tree/bcdb7e5738b0299bc16c24559c1f6b7faef3b4db)
was built with [Pumita's recipe](https://github.com/casanovaalonso/pumita/tree/daabdd98cb23d7bc9e5fedde99f841ae1d0f8844)
in Release mode, H64 AUTO → 4, CPU AVX2 off. All 10,240 experts fit on
the GPU. An initial launch failed at DLL loading before any generation.
All timings below use the same executable in the working Windows environment.

## MTP results

**MTP preserved every output ID on the four measured prompts for both
packs.** The two MTP launches per pack generated 8,192 measured tokens
in total. Each sequence matched the plain runs and its historical hash.
Warm-up IDs also matched across modes. Rates are output tokens/s.

| Pack | Mode | First decode | Second decode | Pooled decode | Including prefill | Matching prompts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [2.25](../../results/qwen4-caldera/spec-mtp-uniform.json) | Off | 108.26 | 108.63 | 108.44 | 95.27 | 4/4 |
| 2.25 | MTP | 149.18 | 151.16 | 150.16 | 125.49 | 4/4 |
| [2.75](../../results/qwen4-caldera/spec-mtp-d275.json) | Off | 107.97 | 108.33 | 108.15 | 85.28 | 4/4 |
| 2.75 | MTP | 182.42 | 182.01 | 182.22 | 125.12 | 4/4 |

Decode increased by **41.72 tok/s (+38.5%)** for 2.25 and **74.07 tok/s
(+68.5%)** for 2.75. Including prefill, both delivered about 125 tok/s
because 2.75 spent longer reading these short prompts. The engine
reported 2,594 of 4,002 proposals accepted for 2.25 and 2,874 of 4,062
for 2.75. Its default prompt lookup policy remained enabled with drafting.

| Row | 2.25 off → MTP | 2.75 off → MTP |
| --- | ---: | ---: |
| 0 | 108.13 → 126.30 | 115.52 → 247.86 |
| 1 | 109.08 → 216.14 | 109.76 → 228.62 |
| 2 | 108.41 → 140.55 | 95.49 → 141.84 |
| 3 | 108.15 → 143.30 | 114.32 → 154.00 |

MTP was a follow-up after the initial DFlash 2 parity failure. Each
series includes its own plain baseline. Both use the same prompts.
The two packs generate different continuations, so their relative
speeds can change with the text.

## DFlash 2 results

The last column counts measured prompts whose entire 512-token sequence
matched the plain run in both repetitions.

| Pack | Mode | First decode | Second decode | Pooled decode | Including prefill | Matching prompts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [2.25](../../results/qwen4-caldera/spec-uniform.json) | Off | 105.25 | 108.38 | 106.79 | 93.70 | 4/4 |
| 2.25 | DFlash 2 | 108.30 | 148.20 | 125.14 | 109.66 | 0/4 |
| [2.75](../../results/qwen4-caldera/spec-d275.json) | Off | 108.22 | 108.09 | 108.16 | 84.90 | 4/4 |
| 2.75 | DFlash 2 | 162.55 | 162.58 | 162.56 | 142.10 | 1/4 |

Measured decode increased by **18.35 tok/s (+17.2%)** for 2.25 and
**54.41 tok/s (+50.3%)** for 2.75, calculated before rounding. The engine
reported 3,030 of 4,384 proposals accepted for 2.25 and 2,982 of 4,314
for 2.75. These counters include the engine's default lookup policy.
The previously reported 93.39 tok/s for 2.75 came from an earlier build.
The new comparison uses only the paired baselines above.

**The greedy parity check failed for both packs.** Repeated launches of
each mode produced the same IDs within that mode. With speculation off,
every measured sequence matched its historical hash. With DFlash 2,
seven of eight sequences changed. The table gives pooled decode rates
and the first different output index (zero-based) for each prefix.

| Row | 2.25 off → on | First difference | 2.75 off → on | First difference |
| --- | ---: | ---: | ---: | ---: |
| 0 | 103.68 → 106.71 | 153 | 115.55 → 232.29 | Identical |
| 1 | 109.11 → 209.45 | 19 | 110.00 → 175.31 | 11 |
| 2 | 106.25 → 116.77 | 15 | 95.72 → 136.58 | 0 |
| 3 | 108.30 → 108.06 | 27 | 113.76 → 137.47 | 13 |

For 2.25 the largest timing swings between DFlash 2 launches were on
rows 2 (92.53 → 158.21) and 3 (86.81 → 143.08), despite identical
outputs and draft counts between launches. The cause remains unknown.
Different continuations can route to different experts, so the pooled
rates describe observed generation speed. They cannot isolate the cost
of generating identical text. No quality comparison was run on these
continuations.

## What the rates measure

Each pack and drafter combination gets four fresh Caldera processes.
A1 and A2 use `--spec 0`. B1 and B2 use `--spec 8` with either
`--drafter mtp` or `--drafter dflash2`. Both drafters are in both packs.
The order is A1, B1, B2, A2. Each process runs one request at
a time, with greedy decoding, 1,024 context positions, prefill chunks of
256, prompt cache off, direct PLE reads and `qwen4exp-40x256.prof`.
The fixed stop ID 248319 allows long continuations past chat boundaries.

Both packs use [the same token inputs](qwen_h64_smoke_d275.json) as the
[earlier D275 timing study](QWEN_D275.md#development-measurements).
Each process warms up on row 4 (128 in, 64 out), then generates 512 tokens
from each of four 128-token prefixes (rows 0–3). The uniform pack's
usual smoke test uses different prompts. Here each pack has its own
[historical output hashes](../../results/qwen4-caldera/d275.json)
for the four shared prompts, computed over little-endian int32 token IDs.

For each mode, divide 4,096 emitted tokens by the sum of the eight
engine decode times. For the rate including prefill, add the eight prompt
times to that denominator. Both exclude startup, warm-up and network time.
Draft proposals count toward throughput only when emitted. Short greedy
continuations give no estimate of concurrent throughput, long-context
speed or sampled chat latency.

## Reproduce one pack

Follow the [Windows build and verification guide](../../docs/qwen4-amd-windows.md)
through GPU selection. Use the current Pumita checkout for the benchmark
script. Stop the chat server and other GPU workloads.
From the Pumita root in the same shell, use a fresh output directory.

```powershell
$env:HIP_VISIBLE_DEVICES = $physical
$drafter = 'mtp' # Or 'dflash2' for the separate series
& $python -EBs experiments/trellis_hip/qwen_spec_abba.py --pack $pack --model $model --engine $engine --engine-sha256 $engineHash --drafter $drafter --out "build/spec-$drafter-$pack-01"
if ($LASTEXITCODE) { throw 'Inspect the run logs and token checks' }
```

Repeat with the other pack after updating both `$pack` and `$model`.
The [runner](qwen_spec_abba.py) saves each process's stdout and stderr
and records timing, placement, draft counters and output hashes in
`report.json`. Check `identical` across modes, each `historical_match`,
expert residency and the two separate rates per mode before comparing
pooled rates. The runner exits with a failure after saving a complete
report if any token sequence differs, as happened with DFlash 2.
Matching output IDs on these prompts does not test logits
or general model quality.
