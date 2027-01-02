# Qwen4 importance allocation and paired task pilot

This early pilot used a layer-wise H64 and Q4_K variant. The released
[D275 pack](QWEN_D275.md) selects scalar Q4 per expert and projection.
See [Radeon benchmarks](../../docs/qwen4-radeon.md) for the released packs.

## Qwen4 development results on RX 9070 XT

### Controlled generation speed

On Windows, the same Caldera HIP executable ran STQ, H64, H64 and STQ
in that order. Each pass started a fresh process, warmed up on a separate
prompt and generated 512 greedy tokens for each of four 128-token inputs.
Each model produced 4,096 timed tokens across its two passes.

| Pack | File size | Prefill (tokens/s) | Decode (tokens/s) | Decode (ms/token) |
|---|---:|---:|---:|---:|
| Caldera STQ | 28.51 GB | 109.56 | 75.27 | 13.29 |
| Uniform H64 | 25.32 GB | 101.41 | 92.58 | 10.80 |

H64 generated 23.0% more tokens per second on these prompts. STQ processed
the input faster. One prompt accounted for 61% of the decode time saved.
Changing expert placement changed latency while preserving every generated
token within each model. The mixed pack was outside this comparison.
See the [per-prompt timings and GPU profile](QWEN_DECODE_512.md).

### Task scores and historical 64-token probes

| Pack | MMLU | ARC-Challenge | 64-token probe (tokens/s) |
|---|---:|---:|---:|
| Caldera STQ | 373/456 (81.80%) | 243/256 (94.92%) | 67.71 |
| H64 (this release) | 369/456 (80.92%) | 243/256 (94.92%) | 67.61 |
| H64 + Q4_K | 368/456 (80.70%) | 243/256 (94.92%) | 70.61 |

The final panel contains 712 questions, including the first 178. It uses
eight questions per MMLU subject and 256 four-choice ARC questions.
These are zero-shot development subsets, with the highest probability
among four single-letter answers. ARC questions appeared in earlier
studies. These scores are not official full benchmarks. The paired
differences are exploratory.

The speed column uses four greedy continuations of 64 tokens after
128-token prefixes at the end of the panel. It excludes loading and
prompt processing. At the earlier checkpoint the same prompts yielded
89.80 tokens/s for H64, 68.85 for STQ and 69.67 for the mixed pack.
Runs were sequential on a shared Windows machine. Load failures and
restarts occurred before the first checkpoint. Timing is sensitive to
background activity. The final H64 run overlapped a model upload. The H64 file is 11.19% smaller than the STQ file.

A separate frozen development run on 1,472 windows (186,944 predictions)
used the original and bit-exact direct readers for H64. BF16 perplexity
was 4.9980, STQ 5.0526 and H64 5.0945. Mean KL from BF16 was 0.08205
nats for STQ and 0.16855 for H64. STQ was closer to BF16 on both measures.
This partial comparison does not measure the fused reader's perplexity.
The task panel uses the fused H64 reader. No general quality advantage
has been established.

H64 gained 20 correct MMLU responses and lost 24 relative to STQ.
The difference was −0.88 percentage points (paired bootstrap 95% interval
−3.73 to +1.76). On ARC, five gains offset five losses. These intervals
do not establish equivalence. The two short timing probes gave different
rankings. Use the longer comparison above for generation speed.
The mixed pack did not improve accuracy over H64.

[Interim measurements](../../results/qwen4-caldera/panel-178.json) ·
[Final measurements](../../results/qwen4-caldera/panel-712.json)

The [fork revision used for the panel](https://github.com/casanovaalonso/caldera/tree/e1006451ddb354cc41343a1db717cb2c56a36f1b)
supports all three formats. Export aggregate reports from completed local
scores using `qwen_release_report.py --checkpoint 712` or `--checkpoint 178`.

## Decision and byte budget

Test whether reallocating bytes to high-error routed layers improves task
accuracy over uniform H64, and compare it with the STQ pack under the same
two ceilings. Keep the 17 non-expert content sections fixed. Use the same
Caldera executable for all three packs. Do not mix these scores with the
[historical comparison](QWEN_CALDERA_RUN.md), which uses other readers.

| Pack | Routed bytes | Bits per routed weight | Whole file ceiling |
|---|---:|---:|---:|
| STQ reference | 12,232,654,848 | 3.0380 | 28,514,016,766 |
| H64 | 9,059,696,640 | 2.2500 | 28,514,016,766 |
| 26 H64 + 14 Q4_K layers, planned | 12,230,590,464 | 3.0375 | 28,514,016,766 |

Each of the 40 layers contains 256 experts, each with three 2,048 × 512
matrices. Promoting one full layer costs 226,492,416 bytes. Fourteen
promotions leave 2,064,384 routed bytes unused (0.017%). The file size
check includes 2 MiB section alignment and actual serialized metadata.
No padding is added to claim byte equality. The pack's advertised STQ
name and the routed-only rate use different denominators.

The fork already dispatches grouped operations per layer. Its marked
v7 layout now permits whole layers of type 224 or type 12. This avoids
changing how the active eight experts are batched. It cannot assign
different precisions to neighboring experts in the same layer.

## Selection before evaluation

For each calibration token t, keep the teacher's eight expert IDs and
recompute their logits from captured BF16 inputs and routers in FP32.
Apply a normalized softmax in FP64 on those IDs. This is an approximation
to the original routing probabilities. For each layer, estimate

    D = sum_e sum_t p(t,e)^2 * ||FFN_H64(e,x_t) - FFN_BF16(e,x_t)||^2.

Use the 262,144 calibration tokens to calculate routing mass. Evaluate
the local FFN error at up to 256 equal-mass midpoints per expert or on
every observation for rare experts. An unseen expert contributes zero.
The ranking file reports counts, squared weights, distortion and relative
error. Promote the 14 largest absolute layer scores, breaking ties by
ascending layer ID. Encode all three matrices from the original BF16 with
ggml Q4_K. Reuse the verified circular banks for every other layer.

This additive proxy omits cross-expert cancellation, downstream sensitivity
and the actual residual error of Q4_K. It is not Fisher. The top-k solution
maximizes covered proxy error under equal incremental costs. It cannot
establish an optimum for perplexity or tasks. Gains over uniform H64
would include the benefit of the extra bytes. To isolate the selection
rule, build a separate random allocation with `--random-seed 20261224`
and a distinct output when storage allows.

## Frozen development panel

The primary comparison is mixed minus STQ accuracy per task. Also report
mixed minus H64 and STQ minus H64. Keep each question's ordering, label,
input, reader and context identical. Report wins, losses, answer changes,
percentage-point differences, paired question bootstrap intervals
(10,000 draws, seed 20261224) and descriptive two-sided exact McNemar
p-values. No claim of equivalence or adjustment for multiple tests.

| Task | Items | Sampling |
|---|---:|---|
| MMLU | 456 | 8 per subject, all 57 subjects, excluding the previous 256-row panel |
| ARC-Challenge | 256 | Four-option questions, including numeric labels mapped in order |

These are development subsets. ARC test questions were used in previous
continuation-scoring experiments. Sampling uses hashed IDs and filters
duplicates, prior 32-token spans and long prompts. The first 178 rows
also form a smoke panel and must not be counted twice. There are 66,118
prompt tokens per model, maximum length 434. Expanded input SHA-256
`222bb88e9102fa72383c1a5c370c132c63c890872ed453c11df5840a19639137`.

Use raw zero-shot completion without chat wrapping, no prompt reuse or
speculation, fresh context 512. Score the next token after `Answer:` for
the four space-prefixed letters. Force a fixed dummy A to read the full
vocabulary row at the final prefix position. Check position, target and
normalization. Do not compare directly with few-shot MMLU, ARC normalized
continuation accuracy or free generation. For the 198,354 prompt tokens
across three packs, 90 tokens/s would give 36.7 minutes before model
loading, per-request overhead, checking files and contention.

## Local commands

Use the [BF16 inputs](QWEN_BF16.md), the existing corpus manifests and
captures, a verified ggml CPU DLL under `build/amd-fork/bin`, the local
Caldera fork under `build/caldera-fast` with its pinned H64 table and
the mixed reader built as `bin/basalt-mixed.exe`. The ranking also
uses the CPU `study_decode.dll` from the refined encoder build. Prepare
the two task exports once. Add `--verify` to check existing exports.

```powershell
$py = ".venv-agent/Scripts/python.exe"
$lab = "experiments/trellis_hip"
$env:OPENBLAS_NUM_THREADS = "3"
$env:OMP_NUM_THREADS = "3"
$env:PYTHONPATH = "$lab;tools;tests/reference;../llama.cpp/gguf-py"
& $py -B "$lab/qwen_task_data.py"
& $py -B "$lab/qwen_task_data.py" --expanded
& $py -B -u "$lab/qwen_importance.py"
& $py -B "$lab/qwen_mixed.py"
& $py -B -u "$lab/qwen_mixed.py" --out build/qwen4-importance/Qwen4-H64-Q4K.basalt
& build/caldera-fast-build/trellis_h64_cpu.exe --verify-mixed build/qwen4-importance/Qwen4-H64-Q4K.basalt
& $py -B "$lab/qwen_panel.py"
```

The packer checks the pinned base header, bank manifest, calibration
identity, layer sizes, copied section hashes, routed SHA-256 readback
and both byte ceilings before publishing a new file. It refuses to
overwrite an existing pack. Keep 13 GiB free beyond the projected output.

The historical comparison is frozen at 1,472 windows. Leave its checkpoints
intact and do not resume it. Once the mixed pack passes validation and
the adapter is free, run the independent panel on the discrete HIP 6.4 adapter.

```powershell
$env:HIP_PATH = "$env:ProgramFiles/AMD/ROCm/6.4"
$env:PATH = "$env:HIP_PATH/bin;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "1"
& $py -B -u "$lab/qwen_panel.py" --run
```

The runner checks three items per model first, then resumes from the
next item. It acquires both evaluation locks and checks the executable,
model and input identities. Results stay under `build/qwen4-importance/tasks`.
The same command resumes interrupted panels. Inspect each engine log for
placement of all 10,240 experts before comparing throughput. CPU checks
alone cannot confirm GPU viability or any accuracy gain.

## Interim checkpoint, 2026-12-24

The three readers scored the same first 178 development questions using
one executable. Run `qwen_task_report.py --inputs build/qwen4-task-data/expanded/inputs.jsonl --runs build/qwen4-importance/tasks --checkpoint 178`
from the repository root with the script path prefixed by `experiments/trellis_hip/`.

| Pack | MMLU | ARC-Challenge | Greedy decode, tokens/s |
|---|---:|---:|---:|
| STQ | 89/114 | 60/64 | 68.85 |
| H64 | 91/114 | 61/64 | 89.80 |
| H64 + Q4_K | 88/114 | 61/64 | 69.67 |

Each timing covers four 128-token prefixes and 64 generated tokens per
prefix, excluding prefill and loading. This single short run is sensitive
to system load. Mixed lost three MMLU answers and gained none against H64
(exact two-sided McNemar p = 0.25). ARC predictions matched H64 exactly.
This interim sample shows no established benefit from promotion. It is
included in the full panel and must not be added to the final counts.
