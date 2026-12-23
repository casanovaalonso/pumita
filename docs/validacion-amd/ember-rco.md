# Ember 2B global expert allocation

Can a model-wide objective beat the [local importance ranking](ember-ldlq.md)
at the same payload size? Keep both 4-bit Engram tables, all non-routed
weights and the candidate library fixed. Each of 736 routed experts gets
one decision covering gate, up and down together. Exactly 248 use Q4_0
and 488 use per-expert LDLQ Trellis, or 3.00815 bits per routed weight.
This rate excludes the rest of the checkpoint.

## Development results

| Reloaded model | PPL | KL from FP32 (nats) |
|---|---:|---:|
| Original FP32 | 14.89054 | 0 |
| LDLQ with local importance | 15.42996 | 0.041795 |
| LDLQ with RCO | 15.25201 | 0.028304 |

RCO reduced KL by 32.28% and PPL by 1.15% relative to local importance.
It had lower KL on 502 of 512 paired windows and lower NLL on 363.
PPL remained 2.43% above FP32. Both quantized models were scored again
in the same run. These figures cover one seed and a reused development
split. They do not measure long-context accuracy, other models or throughput.
RCO also uses additional calibration and compute.

[Window scores, search trace, assignments and hashes](../../results/trellis-amd/ember-rco-dev.json)

## Search

This is a binary, equal-cost adaptation of [RCO](https://arxiv.org/abs/2605.00649)
([reference implementation](https://github.com/IST-DASLab/RCO)).
Like the [LookAtMyQuant Qwen4 experiment](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB#method),
we use 960 updates and recompute routes during search. Ember optimizes
individual experts with two formats. The Qwen recipe groups experts by
frequency and offers a different range of rates. Scores are not comparable.

1. Select 8,640 distinct windows without replacement from the original
   fit pool. Crop 32 contiguous tokens from each at a random offset.
   Cache FP32 final hidden states and apply the original language head.
   The search uses nine crops per step and forward KL at all 276,480
   positions. The calibration pool can overlap LDLQ calibration.
2. Initialize the log-odds from the rank of the local error reduction.
   Shift them so the sum of sigmoid probabilities is 248. Add independent
   logistic noise and use the highest 248 scores in the forward pass.
   Use the sigmoid of the noisy scores divided by temperature for the
   straight-through gradient. This is a biased gradient estimate.
3. Freeze weights and backpropagate through the full model. Project the
   gradient onto the budget constraint's tangent space, apply Adam, shift
   logits by bisection and transport the first moment by projection.
   The learning rate follows a cosine schedule from 0.08 to 0.01.
   Temperature decays geometrically from 1 to 0.15. Seed 20261223.
4. Export the top 248 logits without noise at step 960 only. Reload both
   files in fresh evaluation code with Ember's original recurrent attention.
   Score 512 development windows of 128 tokens each (65,024 next-token
   targets). PPL is the exponential of mean negative log likelihood.
   KL is the mean forward divergence from FP32 in nats per target.

The search uses a parallel triangular solve for short zero-state KDA
sequences. CPU tests compare outputs and gradients against the recurrence.
Q4_0 codes expand only when needed during forward and backward passes.
The scoring process uses decoded FP32 weights on Windows ROCm. This is
a custom research checkpoint without GGUF or llama.cpp support.

## Local replay

First run the [LDLQ replay](ember-ldlq.md#local-replay) through packing.
Retain the original checkpoint, fit and development arrays, candidate
directory and importance file. Use new paths for the search and output.
The teacher cache takes about 1.13 GB. Stop if any command fails.

~~~powershell
$env:PYTHONPATH = ".;tools;tests/reference"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".venv-agent/Scripts/python.exe"
$lib = "build/ember-2b/replay"
$base = "build/ember-2b/replay.safetensors"
$root = "build/ember-2b/rco-replay"
$model = "build/ember-2b/replay-rco.safetensors"
$record = "$root/search/step-0960.json"
& $py -B tests/reference/ember_rco_teacher.py $root
& $py -B tests/reference/ember_rco.py $root $lib $base
& $py -B tests/reference/ember_packed.py $lib $model $record
& $py -B tests/reference/ember_compare.py $lib $base "$root/dev.json" $model $record
~~~

The search trace records noisy fit KL, gradient norm and absolute expected
budget error per step. Replay hashes identify a specific run, including
timings in the search record. GPU arithmetic and metadata can vary.

## Allocation and cost on RX 9070 XT

The final allocation retained 121 promotions and exchanged 127. The last
five blocks received 139 promotions, up from 94. The first seven received
none. This pattern motivates a comparison with a depth-only rule before
attributing the entire difference to learned expert sensitivity.

Exactly 762 projections changed (254 experts times three). All 2,059
remaining tensors matched, including both Engram tables. Each payload
contains 1,067,805,755 bytes. The RCO file occupies 1,068,075,203 bytes,
104 bytes more than the importance file due to header metadata.

FP32 target capture took 128.4 seconds. The 960 optimization steps took
520.7 seconds with a peak PyTorch allocation of 10.23 GB. These timings
exclude the initial LDLQ run, model loading, packing and evaluation.
An earlier implementation with expanded candidate weights was stopped
after 40 steps. Expanding Q4_0 codes on demand reduced the first 40 steps
from about 92 to 23 seconds and retained the same step-40 promotion set.
