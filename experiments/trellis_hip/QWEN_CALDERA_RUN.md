# Qwen4-35B-A3B local Caldera run, 2026-12-24

Windows x64, Radeon RX 9070 XT. The [Caldera reader and tests](https://github.com/casanovaalonso/caldera/tree/0cf1ed5c6dc32b26a4bd5c6f4c1df82ef63cbbc7)
build on [the original control](https://github.com/casanovaalonso/caldera/tree/d9e719f20cf306e1bc75af2136ab91058a334b02).
Original control SHA-256 `d406f98829c7b789e085616952255533165079907a940e7674cf4c109b949630`.

This document records historical HIP 6.4 experiments and their pinned
artifacts. Its HIP 6.4 reproduction commands are not the current SDK setup:
the maintained encoder and launcher require HIP 7.2.1, as described in the
[current Windows runbook](../../docs/qwen4-amd-windows.md). Historical score
hashes remain historical controls; a new runtime does not imply byte parity.
The fused diagnostic runner bounds READY, score and QUIT protocol phases
with `--timeout-s` (600 seconds by default), killing only its own stalled
child. A timed-out trace retains its logs but does not publish `run.json`.

## What the two comparisons measure

The [reader pilot](../../results/qwen4-caldera/h64-fused-pilot.json) held
the H64 weights fixed. Fusing the reader raised generation from 15.60 to
98.32 tokens/s on four prompts. Only one continuation matched exactly.
On 20 forced windows the two readers agreed on 95.16% of top predictions.
This measures inference speed. It says nothing about encoder speed.

The separate [development snapshot](../../results/qwen4-caldera/paired-1472.json)
covers 1,472 of 2,048 windows (186,944 scored positions). It uses the
original and bit-exact direct H64 readers, excluding the fused pilot.
Each row reports perplexity for the second model and mean forward KL
in nats per position. BF16 perplexity was 4.99802. These are **partial**
development results on reused inputs.

| Reference → candidate | Candidate PPL | KL | Top-1 agreement |
|---|---:|---:|---:|
| BF16 → STQ | 5.05256 | 0.082053 | 89.87% |
| BF16 → H64 | 5.09447 | 0.168549 | 85.80% |
| STQ → H64 | 5.09447 | 0.180097 | 85.43% |

The linked JSON files contain the measurements. Paths under `build/`
refer to local artifacts. A fresh checkout lacks weights, the six pinned
inputs in [the corpus exporter](qwen_bf16_corpus.py), score files and
pause receipts. The fused runner checks all 23 committed chunks at its
original boundary. The current reader resolves the optional Windows memory counters in
`tools/bench_package.py` relative to the checkout, including with `python -E`. See [reader build options](https://github.com/casanovaalonso/caldera/blob/0cf1ed5c6dc32b26a4bd5c6f4c1df82ef63cbbc7/docs/model-file/trellis-h64-decode.md).

## Current reader for new H64 runs

Use `build/caldera-fast/bin/basalt.exe` from the local Caldera branch
`codex/qwen4-h64-decode` with the existing H64 pack. No repacking is needed.
The CMake default `BASALT_H64_DECODE=AUTO` selects fused FP32 (4) for a
single gfx1201 HIP target with the pinned table. Reconfigure older build
directories with `-DBASALT_H64_DECODE=AUTO` to clear their numeric choice.
The exact reader (1) remains available for reproducing prior results.

The local build selected 4 with diagnostics and routing capture disabled.
Both CPU tests passed. The 79,804-byte H64 GPU code section and its
read-only data matched the timed fused executable byte for byte. The new
executable has not yet been rerun on the GPU. The reported throughput
belongs to the pilot. The SHA-256 digests are
`a4d9c91090e6acfed1c61fd2927beb86bd53a5f2ad37abe934fbb28f800023d6`
for the executable and
`0c42900f84d5d1c8df6a6ac5915fdb77c2c011c4ee00437d2501c9baa92a2ee9`
for the H64 GPU code section.

## Control and packaging

The full [BF16 sweep](QWEN_BF16.md) used the NumPy moment control and
HIP encoder. First full capture started at 01:56:30 CET and all 40
banks were ready at 03:49:32 CET (1 h 53 min 02 s including capture and
process overhead). The sum of bank encoder timers was 4,533.56 seconds.
Seven of 10,240 layer/expert pairs used the identity fallback. The other
pairs had at least one route, which does not establish sufficient sample
coverage per expert. The 262,144 calibration tokens were reused at every
layer.

Verified the capture chain, calibration counts, bank scales and SHA-256
hashes. The SHA-256 of `build/qwen4-bf16-full/banks/manifest.json` is
`906c675cd7ddd375053c55fd24bd811e6d06dd7069d3de8ee9229e63177aeb4c`.
The fork converter replaced routed experts only. Comparing pack section
lengths and hashes showed changes to experts, experts.layout and meta.
All 17 other sections match, including shared weights, PLE, embeddings,
attention, head, draft components and tokenizer.

| Pack | Routed bytes | File bytes |
|---|---:|---:|
| STQ 3.000bpw 16GB | 12,232,654,848 | 28,514,016,766 |
| H64 circular control | 9,059,696,640 | 25,322,475,195 |

## Isolated rocBLAS result

The [three-arm benchmark](QWEN_ROCBLAS.md) on layer 3 has a diagnostic
report in `build/trellis-hip/qwen-rocblas/layer-03.json`. Median wall
time over three rounds was 110.224 s for the control, 36.209 s for
resident serial HIP and 36.261 s with overlap. This is a 3.04x bank
speedup, excluding teacher capture. There was no measured advantage
from overlapping the two streams.

Every control replay matched the saved bank. All six HIP trials agreed
with each other. **The candidate failed byte parity with the control**,
so the benchmark exited with code 1 after saving diagnostics. There were
41,227 changed blocks out of 12,582,912, across 255 experts, affecting
414,355 bytes. The input and hidden moment probes had relative
Frobenius errors of 4.91e-6 and 1.88e-5 respectively on experts 217, 127,
143. These results establish a difference before encoding. They do not
establish a single numerical cause or a model-level quality difference.
The 0.304 relative L2 in the report is restricted to changed blocks.
No candidate weights entered the H64 pack.

## Caldera smoke test

Run `qwen_caldera_eval.py --model h64 --out <new-folder> --generate`
and repeat with `stq` and another fresh directory in the same HIP 6.4
environment as the encoder. Evidence is under
`build/qwen4-bf16-full/caldera-pilot-2/{h64,stq}`. One engine at a time,
GPU 0 after selecting adapter 1, context 512, no prompt cache,
speculation disabled, direct PLE reads. Four 128-token development
prefixes, 64 greedy tokens each. Rates use total tokens divided by the
sum of engine-reported times. Each process also handled four forced
score requests. Memory maxima cover the whole process. VRAM is sampled
per PID via Windows performance counters every 100 ms. Run order was
H64 then STQ, so load times may be affected by filesystem caching.

| Pack | Load s | Prefill tok/s | Decode tok/s | Peak working set bytes | Peak dedicated bytes |
|---|---:|---:|---:|---:|---:|
| STQ | 8.74 | 107.52 | 73.32 | 7,176,830,976 | 12,695,126,016 |
| H64 | 10.95 | 99.16 | 15.78 | 4,274,200,576 | 12,701,458,432 |

Both engines logged 10,240 resident experts. The short decode slowdown
needs profiling. No specific kernel has been established as the cause.
The 508 forced positions in `caldera-pilot-2/paired.json` validate the
binary reader and are excluded as a separate sample in final reporting.
They overlap the first four windows of the full development comparison.

## Full development comparison

After the independent BF16 teacher finishes, run `qwen_caldera_pairs.py`
from the repository root in the HIP 6.4 environment with the worker's
Python interpreter. The program isolates the teacher and Caldera in
separate processes. It scores 64 windows per chunk and saves per-window
metrics, score hashes and run metadata under
`build/qwen4-bf16-full/paired-development`. Only newly created scratch
scores are discarded after the verified chunk is written. On restart
committed chunks with matching identities are reused. The three
directions are BF16 to STQ, BF16 to H64 and STQ to H64. Until progress
reaches 2,048 windows the results are partial.

## Reader transition protocol at window 1,344

The original reader remains the STQ control throughout. Only H64 may switch.
Keep all 21 original chunk files and their SHA-256 values in `pause-1344.json`.
Read back each original identity, including the reader, packs, teacher, data
and evaluation scripts. A changed identity or missing prefix blocks the switch.

Before switching, test the direct 16-bit window decoder against the original
grouped kernel on the same RX 9070 XT. Require bitwise SwiGLU and down
agreement, strict CPU parity and unchanged route padding on synthetic inputs
and first-token captures from layers 3, 18 and 33. Record the other three
experimental kernels separately. They move the transform and change rounding.

Then run the original and direct engines in A–B–B–A order using the existing
H64 pack and the four pilot windows. For each leg, generate four 64-token
greedy continuations and save 508 full-vocabulary forced-score records. Use
the same settings as the original pilot. Require identical hashes across all
four legs for both token sequences and the entire score files. Both total
decode time and total forced scoring time must fall across the two candidate
legs. Exclude loading from these timings. This is a deterministic regression
check on a sample and a short timing experiment. It does not prove equivalence
on all possible prompts.

The benchmark entry point is `qwen_h64_switch.py --benchmark <candidate.exe>
--start 1344 --out <new-directory> --evidence <kernel-summary.json>`.
On acceptance, resume `qwen_caldera_pairs.py --transition <new-directory>/transition.json`.
On rejection, resume the original command without the flag. The transition
reader validates the receipt, the score files and the kernel logs again.
After a switch, `identity.engine` continues to identify STQ, while
`identity.h64_engine` and `identity.transition` record the new executable
and receipt hashes. Never change old chunk identities. Report throughput by
reader revision.

### Direct decoder decision, 2026-12-24

The original process finished its comparison through zero-based window
1,343. Reserving the exclusive GPU lock caused the next BF16 worker to
exit before calculation. The resulting lock error in the original
`pairs.err` was intentional. All 21 chunk hashes were recorded. A replay
of copies reconstructed the same metrics without rescoring. Changing one
copied engine identity caused the expected rejection.

The RX 9070 XT passed 7/7 reader tests plus the pinned-table decoder
test. The direct path matched 61,440 FP32 intermediate and output values
bitwise on the three routed captures. Rotated FP32, WMMA and fused FP32
passed tolerance but changed 53,665, 54,914 and 53,665 values respectively.
The fastest fused kernel reached 11.92× in that resident microbenchmark.
It was excluded from the full-model switch because it changed rounding.

| Leg | H64 reader | Decode ms, 256 tokens | Forced score s, 508 positions | Peak dedicated bytes |
|---|---|---:|---:|---:|
| A1 | Original | 16,387.8 | 38.236 | 12,701,458,432 |
| B1 | Direct | 15,783.2 | 37.038 | 12,701,851,648 |
| B2 | Direct | 15,774.3 | 37.000 | 12,701,851,648 |
| A2 | Original | 16,395.7 | 38.277 | 12,701,458,432 |

Across both legs per reader, generation rose from 15.62 to 16.22 tok/s
(+3.88%). Forced scoring throughput rose by 3.34%. All four 504,592,336-byte
score files matched each other and the historical pilot byte for byte,
as did the generated token IDs. These are repeated measurements of the
same four inputs, with no new independent quality observations. The gain
applies only to H64. The BF16 export, STQ scoring and CPU metrics use their
original implementations.

The switch was accepted at 1,344 of 2,048 windows. The local evidence
directories are `build/caldera-direct-diagnostics` and
`build/qwen4-bf16-full/direct-abba`. SHA-256 identities follow.

| Artifact | SHA-256 |
|---|---|
| Original engine | `d406f98829c7b789e085616952255533165079907a940e7674cf4c109b949630` |
| Direct engine | `9984ad1e2f2276e1a69180062c52eeff826f60ab36a71a78dc0abfd6a0e293aa` |
| Forced scores | `8e35cf143e982f6ae6356fedff649d7e48992debd768bfc8f088f2040c61c8fa` |
| Transition receipt | `550580b7d554233899eb8a327cb17f035ce1aa6cc7b083f13612a8dc7b124a1d` |

The Windows background launcher required .NET SHA-256 checks and the
HIP 6.4 bin directory on PATH. The first launch lacked the PowerShell
hash command. The second stopped before STQ readiness. The next launch
reproduced the BF16 export hash and started STQ. Follow
`pairs-resume-1344-direct-v3.log` and its matching error file.

## Separate full-model fused reader pilot

The fused path changes arithmetic order. Keep its artifacts outside
`paired-development` even if it passes numerical tolerances. This test
changes only the reader of the existing H64 pack. It cannot establish the
pack's absolute quality relative to BF16 or STQ.

Use the unmodified original engine as A and the diagnostic HIP build with
`BASALT_H64_DECODE=4` and `BASALT_H64_ROUTE_TRACE=OFF` as B. The B engine
uses the original 18-byte blocks. It rotates activations, computes gate and
up together with FP32 accumulation and applies SwiGLU in the same kernel.
Measure A–B–B–A with one process at a time, no prompt cache or speculation.
Each leg uses pilot windows 0–3, four greedy generations of up to 64 tokens
and 508 forced positions. Check both replicas for repeatability.

For routing diagnostics build separate executables for variants 0 and 4
using `BASALT_H64_DIAGNOSTICS=ON` and `BASALT_H64_ROUTE_TRACE=ON`.
The original CPU pool dump can miss GPU-resident routing. The diagnostic
copies layer IDs on the device and reads them after synchronization.
Compare every token and position against the forced input. Distinguish a
change in the order of the eight experts from a change to the set of
experts. Check that tracing reproduces the complete score files of the
four untimed pilot inputs byte for byte against the timed run.

Include windows 0–3 once, then windows 64, 192, …, 1984, for 20 paired
windows at 127 scored positions each. Reduce the full 248,320-entry log
probability rows in FP64 with the existing paired evaluator. KL is in nats
from the original H64 reader to the fused reader. Resample paired windows
10,000 times with seed 20261224 for a descriptive 95% percentile interval
on the relative change in perplexity. This is a fixed development sample,
not a claim of statistical equivalence or a task accuracy benchmark.

The local runner expects `basalt-fused4.exe`, `basalt-trace0run.exe`
and `basalt-trace4run.exe` under `build/caldera-fast/bin`. With the HIP
6.4 adapter selected, run `experiments/trellis_hip/qwen_fused_eval.py`
for each stage (`timing`, `trace4`, `trace0`, `report`) using
`--out build/qwen4-bf16-full/fused-study-1472 --boundary 1472`. The
GPU stages require an idle paired evaluator and a verified checkpoint.

### Fused pilot results, 2026-12-24

The RX 9070 XT ran all four timed legs in sequence. Both repeats of
each reader produced identical score bytes and greedy continuations.
Every generation ended at the requested 64 tokens with zero prompt
reuse. The first request of each process is included. Throughput divides
total tokens by total engine time, excluding model loading. Forced
scoring is mean wall time per four windows, including score file writes.

| Metric | Original H64 | Fused H64 |
|---|---:|---:|
| Generation, tokens/s | 15.60 | 98.32 |
| Prompt processing, tokens/s | 94.39 | 93.53 |
| Four forced windows, seconds | 38.85 | 11.08 |
| Peak dedicated GPU memory, bytes | 12,701,458,432 | 12,701,851,648 |
| Perplexity over 2,540 forced positions | 6.80361 | 6.78082 |

Generation was 6.30× faster and forced scoring 3.51× faster. The
prefill rate fell 0.92%. The same model pack was used throughout.
For the 20 windows, relative perplexity changed by −0.335% (paired
bootstrap interval −0.988% to +0.325%). Eight windows had higher
candidate NLL. Restricting the estimate to the 16 additional windows
gave −0.254% (−1.003% to +0.554%). The sample cannot demonstrate
quality improvement or equivalence. Mean KL(original H64 || fused H64)
was 0.00954347 nats per position. Forced top-1 predictions agreed at
2,417 of 2,540 positions (95.16%).

Only one of four free continuations matched exactly. Their common
prefix lengths were 64, 19, 15 and 6 tokens. The same token occurred
at 147 of 256 offsets, but inputs differ after the first divergence.
Use the forced scores for a comparison under identical context.

The instrumented builds reproduced all four corresponding uninstrumented
score files byte for byte. Each trace covered 20 × 127 positions with
matching input IDs and no gaps. Of 101,600 layer/token decisions, 16,016
changed the expert set (15.76%) and 25,188 changed only its order.
The readers shared 97.85% of the 812,800 expert selections. Set changes
rose from 3.18% in layers 0–9 to 25.65% in layers 30–39. These data
show that small local arithmetic differences can coexist with different
routing. They do not isolate a single cause of the output changes.

The fused reader is now the default for new gfx1201 H64 runs. The original
three-way experiment resumed with the exact direct reader and all 23
previous chunk hashes verified. The run logged in
`pairs-resume-1472-direct.log` stopped at the RAM guard after 29 H64
windows of the next batch. Resume at 1,472 using the direct transition
receipt. No fused scores enter that comparison.

| Local artifact | SHA-256 |
|---|---|
| Fused timing engine | `e7db68dcec194da551d9e421a616f5f3c17754a72df294849061f93b02a191c6` |
| Original trace engine | `4074960e6acee112e4a1a7154d64c42aa635144809a9579a7e15b59df91c7fec` |
| Fused trace engine | `ea5938609bfc6227fa1e9840aa1c3143db25965efcf35b37adbe5cecb56140ef` |
| Pilot results.json | `401c23e38e1f3b5ee5916f99690c5c41788f432bdcd5b9d1664a35839799a84e` |
