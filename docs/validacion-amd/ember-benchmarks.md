# Ember 2B RCO benchmark replay

The [model card](https://huggingface.co/Liquor-06/Ember-2B-base) identifies
the original S3 checkpoint as FP32. We use the [published evaluation
code and logs](https://github.com/Zihao-Wu06/Ember-2B-base/tree/0a490ae4a41762ec437693d39aed460c231e6a61/runs/mac_eval)
to compare the [packed RCO checkpoint](ember-rco.md) against the original
author's scores. The sibling Preview model has different weights and a
different prompt format. No BF16 baseline is inferred from training precision.

## Protocol

* Use the original zero-shot continuation prompts. Score HellaSwag and
  ARC-Challenge by character-normalized log likelihood, ARC-Easy and PIQA
  by total log likelihood, and WinoGrande by the suffix after the blank.
  Check the first 1,000 items against published token counts.
* MMLU uses five demonstrations from each subject's development split.
  Rank four answer tokens. Preserve the author's first 10 items per
  subject as a separate comparison. For the remaining questions reuse
  the exact token prefix within each subject, always leaving a token for
  scoring. Check the first cached question of every subject against a full
  forward pass for answer agreement and maximum absolute log probability
  error at most 0.01. Report micro accuracy across all 57 subjects.
* GSM8K uses test questions 1 through 5 as demonstrations. Score the next
  100 to match the published score, then score through question 1,319.
  Score questions 1 through 5 separately using 6 through 10 as examples.
  The combined score therefore uses two demonstration sets. No question
  serves as its own example. Flexible scoring compares the last number.
  Strict scoring requires the answer delimiter. Allow 320 generated tokens.
* HumanEval uses all 164 prompts without demonstrations, up to 384 tokens.
  MBPP uses 500 test prompts with examples 2, 3 and 4 from the prompt split,
  up to 512 tokens. Use greedy pass@1, the author's stopping rules and
  code filters. Run each candidate in a fresh non-root Python 3.12 Docker
  container with no network, no host mounts, a read-only filesystem,
  256 MiB of memory and a ten-second guest timeout. Keep predictions local.
* All nine runs decode RCO to FP32 on the RX 9070 XT. A wave32 HIPRTC
  recurrence accelerates KDA. Random FP32 comparisons at lengths 1, 137
  and 513 had maximum absolute error below 2.4e-7 including recurrent
  states. This does not guarantee bit-identical decoding across hardware.
  Tiny-model greedy tests check unequal prompt lengths and cache reuse.
  The [long-context audit](ember-long-context.md) is separate.

The comparison uses author aggregates, not paired FP32 predictions.
Matching token counts and scripts cannot establish identical upstream
dataset revisions. A larger test split changes the question mix. Never
subtract a score on the complete split from a published subset score to
estimate a quantization effect.

## Reproduction on Windows

Use the [LDLQ setup](ember-ldlq.md) with the pinned Ember code, tokenizer,
config, original index, llama.cpp Python modules, level table and the
RCO checkpoint under build/ember-2b. The benchmark runner checks the hash
of the evaluated file. It does not need the original weight shards.
Install PyArrow for data preparation. Use the same Windows ROCm build as
the RCO experiment for the optional HIPRTC path. Omit --hip to use the
reference recurrence. Run the GPU steps sequentially. Use a dedicated
Docker Desktop Linux engine for code grading.

~~~powershell
$py = ".venv-agent/Scripts/python.exe"
$env:PYTHONPATH = ".;tools;tests/reference"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "2"
& $py -B scripts/ember_benchmark_data.py
& $py -B tests/reference/ember_kda_hip.py
& $py -B tests/reference/ember_choice.py --hip --batch-tokens 3072
& $py -B tests/reference/ember_generate.py --hip --batch 48
docker pull python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
& $py -B tests/reference/ember_safe_grade.py humaneval
& $py -B tests/reference/ember_safe_grade.py mbpp
& $py -B tests/reference/ember_benchmark_report.py build/ember-2b/benchmark-report.json
~~~

Choice and generation scripts resume from saved scores. Grading and report
creation require fresh outputs. The report replays stored likelihoods
through the original multiple-choice functions, checks complete coverage
and rechecks the math answers. The report includes SHA-256 digests of inputs
and prediction files. It excludes text, code completions and raw questions.

## Measured results

[Aggregate report and input hashes](../../results/trellis-amd/ember-rco-benchmarks.json).
The original scoring functions reproduced every saved choice score.
The largest absolute difference in answer log probabilities across
57 MMLU cache checks was 0.00004083 with identical predicted letters.
All 664 generated programs received a pass or fail without timeout or
filter skips. HellaSwag resumed from 25,685 saved option scores after
shared memory pressure increased. The replay checked all 40,168 scores.

| Test | Published FP32 | RCO on published items | RCO full split |
|---|---:|---:|---:|
| HellaSwag | 50.60% | 48.40% | 5,079 / 10,042 |
| ARC-Easy | 64.40% | 64.30% | 1,559 / 2,376 |
| ARC-Challenge | 31.60% | 32.40% | 380 / 1,172 |
| PIQA | 71.20% | 70.60% | 1,280 / 1,838 |
| WinoGrande | 56.20% | 56.50% | 720 / 1,267 |
| MMLU | 23.86% | 25.96% | 3,823 / 14,042 |
| GSM8K | 15.00% | 11.00% | 128 / 1,319 |
| HumanEval | 28.66% | 23.17% | 38 / 164 |
| MBPP | 34.40% | 30.00% | 150 / 500 |

The results on code generation show a loss of 9 and 22 solved problems
respectively. The original model and RCO both scored near chance on MMLU.
Reusing the author's setup does not establish that the calibration and
pretraining corpora were free of benchmark examples.
