# Qwen4 H64 expert placement on the RX 9070 XT

This experiment changes the order of the 10,240 routed experts in Caldera's
device cache. It leaves the model file, router, quantization and HIP kernels
unchanged. The [local regression launcher](QWEN_H64_SERVE.md) uses frequency
for the original uniform H64 pack. Pass `--control` for the shipped order.
The [server guide](../../docs/qwen4-mtp.md) uses the shared control profile
for the rebuilt models.

## Try the frequency profile

The [Caldera revision used for this HIP 6.4 experiment](https://github.com/casanovaalonso/caldera/tree/89631f5c44d253d16bfc7ec3ed37cac9829b7625)
includes the [same file](../../results/qwen4-caldera/h64-frequency.prof).
To try the profile with a newer reader, use the [Windows build guide](QWEN_H64_WINDOWS.md)
and pass the absolute path to the profile. You do not need to recalibrate
or quantize the model.

| Working directory | Argument to append to the uniform H64 command |
|---|---|
| Caldera root | `--expert-profile data/profiles/qwen4-h64-frequency.prof` |
| Pumita root | `--expert-profile results/qwen4-caldera/h64-frequency.prof` |

Omit the argument to return to Caldera's original order. Check that the
log names the intended profile and reports 10,240 pre-filled slots and
10,240 resident experts. Removing experts from the device tier can change
rounding. The results here concern fully populated caches only.

## Method

The fit set contains 262,144 tokens. Each of the 40 BF16 layer captures
records eight expert IDs per token. The generator verifies each receipt,
the model revision, fit digest and the combined digest of all route IDs.
It never reads the four speed prompts or generated continuations.

For each layer, count how often each expert is selected and how often
each unordered pair appears together. A token contributes 28 pairs. The
coactivation profile starts each group with the most frequent remaining
expert. It adds the expert with the highest total pair count against current
members, breaking ties by frequency and then expert ID. The frequency
control simply takes the next eight experts by frequency. Both profiles
order the resulting groups globally by summed frequency. Eight slots
are a heuristic. There is no assumption about hardware page size.

On calibration routes, 18.28% of active pairs occupied the same aligned
group of eight with coactivation, versus 7.11% with the layer-local
frequency control. This metric describes layout. It cannot predict how
many requests hit dedicated memory or how fast the GPU runs.

## Independent validation, 24 December 2026

**The corrected replay passed.** The same patched engine produced
96.8850 tokens/s with the shipped order and 100.2097 with frequency.
The paired gain was +3.4316% (95% interval +1.9930% to +4.7677%).
All 135,168 IDs matched prior references. Code and math gained, while
English and Spanish lost speed on average. See the [replay](QWEN_H64_REPLAY.md)
and [full rates](../../results/qwen4-caldera/h64-replay-rates.md).

The [first validation](QWEN_H64_INCIDENT.md) failed when one process
returned only zero IDs. That result remains invalid. The new run used
the same prompts, a corrected reader and separate evidence.

## Pilot measurements

Three consecutive A-B-B-A runs used the frozen H64 model and Caldera
reader from the [512-token comparison](QWEN_DECODE_512.md). Each leg
started a fresh process, warmed up with a separate prompt and generated
512 greedy tokens on each of four fixed 128-token prefixes. Each arm
contributed 4,096 timed tokens per comparison. Rates use total tokens
divided by elapsed decode time, excluding loading and prefill.

| Control → candidate | Control tokens/s | Candidate tokens/s | Change |
|---|---:|---:|---:|
| Shipped → coactivation | 92.54 | 97.00 | +4.82% |
| Frequency → coactivation | 97.72 | 95.30 | −2.48% |
| Shipped → frequency | 91.03 | 96.68 | +6.21% |

Frequency had the higher pooled rate in both pilot comparisons.
The additional pair counting improved the grouping metric without a
corresponding speed gain over frequency alone. Prefill changed little in
the last comparison (101.36 to 101.47 tokens/s).

| Shipped vs frequency | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 |
|---|---:|---:|---:|---:|
| Shipped, tokens/s | 97.02 | 87.26 | 83.38 | 98.22 |
| Frequency, tokens/s | 98.06 | 98.75 | 96.71 | 93.37 |

All 12 legs matched the previous H64 reference for all 512 generated
tokens on every prompt, plus the 64 warm-up tokens. Every log confirmed
10,240 filled slots and 10,240 resident experts. There were 24,576 timed
output tokens across the 12 legs, with only four distinct prompts.

A few requests slowed down independently of the prompt that had been
slowest in the first experiment. In the frequency versus coactivation
comparison the two grouped legs fell to 88.60 tokens/s on prompt 1 and
89.49 on prompt 4 respectively. In the last comparison the shipped
profile fell to 87.81 on prompt 2 and the frequency profile to 89.08
on prompt 4 in their first legs. All observations are included. The
experiments used the same four development texts after observing their
timings. They cannot establish a general advantage on unseen prompts.
The order of tokens was checked within H64, without comparing logits or
estimating model quality.

Both [frequency](../../results/qwen4-caldera/h64-frequency.prof) and
[coactivation](../../results/qwen4-caldera/h64-coactivation.prof) profiles
contain a 20-byte header, 10,240 ranked pairs of 16-bit integers and a
32-bit inverse slot index. [Raw timings](../../results/qwen4-caldera/placement-512.json)
include both profile hashes for each comparison. For example, append
`--expert-profile results/qwen4-caldera/h64-frequency.prof` to an existing
uniform H64 command launched from the repository root.

## Windows memory diagnostic

A separate incremental Caldera HIP build logged local DXGI usage and
budget on the same adapter. HIP reported a node mask of 2. Windows
confirmed one physical adapter, with only node 0 valid. The diagnostic
checks the physical count before using node 0 in this case.

| Startup stage | Local usage | Process budget | Remaining budget |
|---|---:|---:|---:|
| Before allocating the expert cache | 2.65 GiB | 15.06 GiB | 12.41 GiB |
| After placing the weights | 11.08 GiB | 10.99 GiB | 0.00 GiB |

The engine later reported 4,381 MiB free via the runtime. These are
different accounting systems and sampling points. The changing budget
and the 0.09 GiB excess support the memory pressure hypothesis. They
cannot identify individual evictions or prove a PCIe bottleneck. A cap
based only on the initial budget could also move experts onto CPU, changing
rounding. The diagnostic therefore leaves all sizing decisions unchanged.

The Windows platform memory test passed. The diagnostic reader reproduced
the reference warm-up and all 2,048 measured IDs. It was excluded from the
placement comparisons. The build reused existing HIP objects for unchanged
translation units. A clean build on Linux remains unverified.

## Replaying the original development runs

The commands below assume the pinned local inputs from the BF16 fit and
the H64 panel, the same reader and GPU, and an unused output directory.
The speed runs used the reader at `e100645`. The later Windows diagnostic
uses `7a45887`. The local captures and evaluation windows are outside the
repository. The precomputed profiles can be used without those files.
Use the HIP device index for your discrete card. This run used index 1
with HIP 6.4 on Windows x64, gfx1201. The GPU power limit was not logged.

```powershell
$py = ".venv-agent/Scripts/python.exe"
$lab = "experiments/trellis_hip"
$fit = "build/qwen4-bf16-full/capture"
$out = "build/qwen4-placement-replay"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $py -B "$lab/qwen_expert_placement.py" --capture $fit --output "$out/coactive.prof"
& $py -B "$lab/qwen_expert_placement.py" --capture $fit --output "$out/frequency.prof" --frequency-only
$env:HIP_PATH = "$env:ProgramFiles/AMD/ROCm/6.4"
$env:PATH = "$env:HIP_PATH/bin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -B -u "$lab/qwen_placement_abba.py" --candidate "$out/coactive.prof" --out "$out/abba"
& $py -B -u "$lab/qwen_placement_abba.py" --control "$out/frequency.prof" --candidate "$out/coactive.prof" --out "$out/frequency-abba"
& $py -B -u "$lab/qwen_placement_abba.py" --candidate "$out/frequency.prof" --out "$out/shipped-frequency"
```

To use a profile locally, add `--expert-profile PATH` to the Caldera
command for the same H64 pack. Verify the reader logs 10,240 loaded slots
and 10,240 resident experts. Removing the argument restores the shipped
profile. The reported device cache count does not establish physical
residency in dedicated VRAM.
