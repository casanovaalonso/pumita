# Qwen4 on Radeon · quality and earlier performance studies

[Setup](qwen4-mtp.md) · [Quality](#quality) · [Prefill](#prefill) ·
[Decoding](#decoding) · [Reproduction](#reproduction)

For the current reader, see **[Radeon performance and quality](qwen4-radeon.md)**.
That report covers automatic prefill, latency through 131,072 tokens,
concurrency, board energy and common tests across engines. Start with
[2.25 for speed or 2.75 for lower divergence from BF16](qwen4-mtp.md).
Use `--prefill auto` for one client on a supported build.

This page preserves the original quality protocol, paired prefill experiments
and decoder measurements. Each table describes its own reader and workload.
We used Windows 11 x64, HIP 7.2.1, an RX 9070 XT (gfx1201) with 16 GiB VRAM
and 32 GiB host RAM.

## Which option changes what?

| Decision | Effect | Code or instructions |
| --- | --- | --- |
| H64 or D275 | Changes expert precision and file size. D275 spends extra bits on frequent experts. | [Encoding](../experiments/trellis_hip/QWEN_H64_MIXED.md) · [File layout](https://github.com/casanovaalonso/caldera/blob/main/docs/trellis-h64-mixed.md) |
| `--exact-prefill` | Build switch for prompt processing. Enables packed uniform H64 prefill. The earlier two-slot implementation below saved 180 MiB. Default off in the builder. | [Builder](../experiments/trellis_hip/build_qwen_caldera.py) · [Proof and HIP checks](https://github.com/casanovaalonso/caldera/blob/cba7971822997ee262d44324063d8b1828bb8ac1/docs/model-file/trellis-h64-prefill.md) |
| `--d275-prefill` | Independent build switch for the 2.75 pack. Enables the mixed H64 and Q4 prefill path. Default off in the builder. | [Build instructions](qwen4-amd-windows.md#prepare-the-build) |
| `--prefill auto` | Runtime choice of prompt block size based on available VRAM, pack and decoder. | [Build and launch settings](qwen4-amd-windows.md#automatic-prefill) |
| Plain, DFlash2 or MTP | Changes how the engine generates and verifies the next tokens. Only calibrated MTP uses `cal.bin`. | [Launch flags](qwen4-mtp.md#verify-and-start-chat) · [Verifier](https://github.com/casanovaalonso/caldera/blob/main/docs/model-file/trellis-h64-verify.md) |
| `--ple-io direct` | Keeps the 10.73 GiB per-layer embedding table on SSD. Expert storage alone understates total VRAM needs. | [Memory checks](https://github.com/casanovaalonso/caldera#what-to-check-on-a-16-gib-gpu) |

Use one complete `mtp/` file for the speed tests. The original root file and
the rebuilt file share the target weights and differ in the draft layer.
[Existing installations](qwen4-amd-windows.md#existing-installations) can
keep the original. The new reader requires no weight conversion.

## Quality

| Qwen4-35B-A3B | Routed bpw | KL from BF16 ↓ | Perplexity ↓ | HumanEval pass@1 ↑ | MMLU subset ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 16 | 0 | 4.88856 | — | — |
| Pumita H64 | 2.25 | 0.16817 | 4.99997 | 139/164 (84.76%) | 369/456 (80.92%) |
| Pumita D275 | 2.75 | 0.10889 | 4.97541 | 141/164 (85.98%) | 372/456 (81.58%) |
| Caldera STQ | 3.038 | 0.07902 | 4.94361 | — | 373/456 (81.80%) |

A dash means no matched measurement. The bits per weight column covers routed
experts including metadata. Caldera's nominal 3.000 STQ file uses 3.038
effective bits. This comparison varies precision and format within one
reader. It does not isolate a software engine effect at equal storage cost.

**Distribution and MMLU.** The [recorded runs](../results/qwen4-caldera/d275.json)
use the original packs, the same engine, and fixed development inputs.
KL is the mean `D_KL(BF16 || candidate)` in nats over the full 248,320-token
vocabulary. Perplexity is the exponential of mean negative log likelihood.
We scored 127 next-token predictions per 256-token window, windows 64–127,
for 8,128 teacher-forced positions. The engine context was 512. MMLU uses
eight zero-shot questions from each of 57 subjects, without chat wrapping.
These [development data](../experiments/trellis_hip/QWEN_D275.md#development-measurements)
were reused. The columns do not measure the effect of enabling exact prefill.

D275 reduced KL by 35.25% relative to H64. STQ had the lowest KL among
the compressed packs at a higher storage cost. The three extra correct
MMLU answers for D275 over H64 leave substantial uncertainty.

**HumanEval.** We compared separate runs of the rebuilt files with calibrated
MTP. Each of the [164 Python tasks](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz)
received one greedy continuation, reasoning off, with the supplied function
already in the assistant's Python code block. We allowed up to 512 new tokens
in a 1,024-token context, cut at the closing fence and ran the original
tests under CPython 3.12.12 in WASI. Other templates and sampling protocols
can change the result. [Task-level outcomes and hashes](../results/qwen4-caldera/humaneval.json)
show 130 joint passes, 11 wins for D275 and 9 for H64. The difference of
two passes is inconclusive (two-sided exact McNemar p = 0.824).

### Other engines

[Radiance 2.6.0](https://github.com/ErikBAndersen/radiance/blob/acd90986892f8c6da16342989a24fc4850191d2a/docs/QWEN4-35B.md)
reports mean KL of 0.1566 for IQ6R, 0.1648 for IQ5R and 0.1689 for IQ8R
on 651,762 positions across 223 documents. Its own BF16-weight control with
INT8 KV reaches 0.1366. The corpus, sequence lengths and KV settings differ
from our test. These KL values cannot establish a ranking across engines.

We subsequently compared [the same service prompts](qwen4-radeon.md#serving-one-or-more-users)
and [single-letter questions](qwen4-radeon.md#how-close-was-answer-quality)
across engines, including llama.cpp and Radiance via Brilliance on Windows.
A full comparison of all four quality columns above would require the same
BF16 reference, token IDs, KV precision, extraction and grading rules. That
comparison is still unavailable.

## Prefill

The original controls below used fixed blocks of 256. For results from
the later reader see [packed prefill and parity](qwen4-radeon.md#choosing-a-prefill-block).

### Mixed 2.75

For the later comparison with the cancellation fix and `--mmap-experts`,
see the [separate mapped comparison](qwen4-d275.md#short-prompts).
The following experiment used the earlier reader with resident host experts.

Use the [Windows build guide](qwen4-amd-windows.md#prepare-the-build) to
enable `--d275-prefill`. The table compares the original mixed reader with
the compact reader on the same rebuilt 2.75 file. Each row covers all 164
HumanEval prompts with greedy decoding on one RX 9070 XT, one user, context
1,024, block 256, FP16 KV and direct PLE. Each fresh process performed a
177-token warm-up. Prompt caching and suffix drafting were disabled.

| Decoder | Prefill, total s | First token, median ms | First token, p95 ms | Requests, total s | Stream, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2, width 8 | 336.18 → 49.07 | 1,903 → 286 | 3,185 → 484 | 399.31 → 111.22 | 209.54 → 210.18 |
| Calibrated MTP, width 4 | 336.75 → 70.28 | 1,904 → 402 | 3,186 → 701 | 404.27 → 136.97 | 194.95 → 194.88 |
| Plain | 325.24 → 48.08 | 1,840 → 279 | 3,104 → 475 | 453.58 → 177.20 | 100.42 → 99.21 |

Each entry averages two process statistics per arm in A-B-B-A order.
The client clock runs from GEN to the first visible token or to DONE,
excluding server startup. Streaming excludes the first visible token and
counts the remaining visible tokens until DONE. Plain streaming slowed
by 1.21%. These paired comparisons ran in separate time blocks per decoder.

The [implementation](https://github.com/casanovaalonso/caldera/blob/5c1477063d34a49e3d91cc9bc6f58cea74a57f60/docs/model-file/trellis-h64-prefill.md)
reduces the prompt buffer by 180 MiB. A separate 12 MiB ring keeps
frequent expansion writes away from a slow allocation observed with MTP.
If memory is tight, the reader can reuse the prompt buffer. Performance
depends on placement. Both paths use the same FP16 weights and Q4 math.

**Quality checks.** All 12 processes generated the same 12,936 IDs and
stop reasons. The isolated grader gave the same 141/164 passes. In separate
plain scoring runs both builds reached 372/456 on the MMLU subset and
perplexity 4.975407446 on 8,128 predictions. Full-vocabulary FP32
log-probability rows matched byte for byte within each comparison.
The BF16 KL value above comes from the earlier development evaluation.

Inspect the [build and scoring record](../results/qwen4-caldera/prefill-d275.json)
and [per-task measurements](../results/qwen4-caldera/prefill-d275.csv).
Run `python results/qwen4-caldera/replay_report.py` to verify the output
digests across processes and recompute the latency and throughput tables.

### Uniform 2.25

In the original paired experiment, **2.25 with DFlash2** cut the median
wait for the first visible token by **85.04%**. The prefill step expands
compressed expert weights for batched matrix products. The new transform
preserves the FP16 result while avoiding expensive FP64 additions.
Streaming speed changed little.

| Decoder and tasks | Prefill, total s | First token, median ms | First token, p95 ms | Requests, total s | Stream, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2 · 164 | 333.90 → 48.96 | 1,881.21 → 281.50 | 3,161.84 → 478.94 | 368.47 → 83.05 | 328.14 → 327.02 |
| Calibrated MTP · 164 | 170.06 → 51.33 | 956.33 → 293.33 | 1,596.32 → 509.42 | 215.38 → 96.14 | 243.40 → 245.90 |
| Plain · 12 | 13.04 → 3.96 | 954.90 → 289.97 | 1,804.81 → 554.84 | 18.63 → 9.58 | 116.50 → 115.77 |

Each arrow compares the control with the optimization in one decoder.
The 164 prompts span 102–466 tokens. All output IDs and stop reasons
matched across arms. Both full panels scored 139/164 with identical
pass sets. The plain panel is a shorter diagnostic subset. The decoder
experiments ran in separate time blocks with some background CPU work.

**Limits.** Prompts of at most 65 tokens showed little benefit in a
separate boundary check. Changing the prefill block to 128, 512 or 1,024
changed some greedy outputs even on that control. Use 256 to replay this
experiment. The newer packed path retains the 256-token reduction order.
In the DFlash2 panel, average board power rose from about 191 to 314 W.
The shorter run reduced estimated board energy from 19.52 to 7.26 Wh.
One-second samples exclude startup and the rest of the PC.

### Public build check

The full paired table came from a development build based on
[Caldera dadebf8](https://github.com/casanovaalonso/caldera/tree/dadebf8f428ba0d88175a63fa46690981017ae3a).
We repeated the comparison with that unmodified revision and the
[published implementation](https://github.com/casanovaalonso/caldera/tree/cba7971822997ee262d44324063d8b1828bb8ac1)
built with `--exact-prefill`. The [run manifest](../results/qwen4-caldera/prefill.json)
keeps the original experiment and `release_check` separate.

* On the 12-task DFlash2 subset, the new A-B-B-A run cut median first-token
  latency from **1,830.80 to 273.70 ms** and total time from **27.07 to
  5.84 seconds**. All IDs matched.
* A single full run of the published 2.25 path took **84.95 seconds**,
  with median first token **285.35 ms** and p95 **519.70 ms**. All 164 outputs
  matched the archived reference and the isolated grader confirmed **139/164**.
* The 2.75 mixed pack kept the original path and the same 0.42 GiB buffer
  requirement. Five DFlash2 regression outputs matched between builds.
  That earlier build enabled only the uniform switch.

## Decoding

Earlier shared-verifier test on five short Qwen4-HIP tasks, greedy with
natural stopping. Values average two fresh processes per mode, in visible
tokens/s after the first token. Prefill and stop IDs are excluded.

| Pack | Plain | Calibrated MTP · width 4 | DFlash2 · width 8 |
| --- | ---: | ---: | ---: |
| 2.25 | 121.03 | 243.28 | **292.11** |
| 2.75 | 116.16 | **241.31** | 227.55 |

Use the [five-task replay](qwen4-mtp.md#optional-five-task-check) and
[per-run evidence](../results/qwen4-caldera/shared-verify.json) to check a local
build. The separate 512-token generation test uses fixed lengths and engine
decode time. Its rates are listed in the [launch guide](qwen4-mtp.md#choose-a-decoder).

## Reproduction

From the repository root, run the following with Python 3.11 or later.
It uses only the standard library.

```powershell
python results/qwen4-caldera/replay_report.py
```

The script checks [1,360 uniform rows](../results/qwen4-caldera/prefill.csv),
[1,968 mixed rows](../results/qwen4-caldera/prefill-d275.csv) and
[1,968 mixed rows with mapping](../results/qwen4-caldera/prefill-d275-mapped.csv).
It checks file digests, recorded token hashes, stop reasons and A-B-B-A
summaries. It cannot regenerate tokens or execute HumanEval tests from hashes.

For a hardware comparison, use [two dedicated checkouts](qwen4-amd-windows.md#prepare-the-build),
one build directory each. Keep the rebuilt file for the chosen pack,
profile and driver fixed. Add `--mmap-experts` to both arms for the
mapped panel only. Set FP16 KV, direct PLE, context 1,024, block 256, one slot,
`--prompt-cache 0`, `--suffix-draft 0` and greedy sampling. Use the
[decoder settings](qwen4-mtp.md#verify-and-start-chat) in each process.
The benchmark used the engine's `--serve` pipe with tokenized inputs.
HTTP, tokenization, model loading and warmup are excluded.

* Start fresh processes in A-B-B-A order. Warm each once with 177 input
  tokens and a limit of 16 new tokens. Submit one request at a time.
* Time from writing `GEN` to the first visible ID and to `DONE`. Prefill
  uses the engine's own counter. Count visible tokens after the first for
  each request and divide their sum by total time from first token to `DONE`.
* Calculate each statistic within a process, then average the two values
  per arm. Where included, the bootstrap resamples prompts within the
  observed runs. It cannot measure variation across different GPUs.

[Earlier timing series](https://github.com/casanovaalonso/pumita/blob/887c4640609a8672e1e6ba4ad071ae53c5e071ff/README.md#earlier-reader-with-the-serial-mtp-fix)
· [Quantizer and research notes](../experiments/trellis_hip/README.md)
