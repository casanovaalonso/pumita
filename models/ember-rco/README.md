---
license: apache-2.0
base_model: Liquor-06/Ember-2B-base
base_model_relation: quantized
language:
- en
pipeline_tag: text-generation
library_name: pumita
tags:
- quantized
- moe
- trellis
- amd
- rocm
- base-model
---

# Ember-2B-base-Trellis-LDLQ-RCO

A **1.07 GB** mixed-precision checkpoint for English text and code
completion, built from [Ember-2B-base](https://huggingface.co/Liquor-06/Ember-2B-base/tree/469b555a1583042b7cc22fb81b91322b81fc9843)
with [Pumita](https://github.com/casanovaalonso/pumita).
The original model has 1.97 billion parameters, with about 390 million
active per token. This is the base model. It has no chat template or
instruction tuning.

**Use the included runner.** This custom safetensors layout requires
the Pumita reader. Standard Transformers loaders, llama.cpp,
GGUF tools and hosted inference widgets cannot load it directly.
The reader expands weights to FP32 before inference. Allow at least 16 GB
of available system RAM for the short CPU example. The file size does
not represent inference memory. No throughput gain is claimed.

## Quick start on Windows

Install Git and Python 3.12. Download this repository including its
weights. In PowerShell, open the folder containing this README and
run the following commands. The first example uses CPU PyTorch.

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
& $py .\run_ember.py --prepare --device cpu --prompt "def fibonacci(n):" --max-new-tokens 12
~~~

The first run downloads pinned Git sources into .ember-runtime under
the working directory. Review the runner and sources before executing
them. It checks the SHA-256 of the checkpoint, tokenizer and metadata.
It imports the [packed reader](https://github.com/casanovaalonso/pumita/blob/da61f9b6215f330a75354fd3cbc5a6c59586f36a/tests/reference/ember_packed.py),
[Ember's runtime](https://github.com/Zihao-Wu06/Ember-2B-base/tree/0a490ae4a41762ec437693d39aed460c231e6a61)
and the [GGML block codecs](https://github.com/casanovaalonso/llama.cpp/tree/3b72f5d9390999bf31b2484505f71a2c08d704c5/gguf-py).
No original FP32 weight shards, calibration data or compiler are needed.
The base-index.json file identifies the source checkpoint for verification.

For subsequent offline runs, use the same working directory and omit
--prepare. The default prompt ends with a newline after the function header.

~~~powershell
.\.venv\Scripts\python.exe .\run_ember.py --device cpu --max-new-tokens 12
~~~

On a supported AMD system with an existing ROCm-enabled PyTorch environment,
install requirements.txt there and use --device cuda. ROCm uses the PyTorch
CUDA device interface. The CPU wheel above cannot access the GPU.
Use a fresh --cache directory if a dependency checkout was modified.

## Evaluation

The [author's S3 results](https://github.com/Zihao-Wu06/Ember-2B-base/tree/0a490ae4a41762ec437693d39aed460c231e6a61/runs/mac_eval)
use FP32 weights. We evaluated the quantized file on a Radeon RX 9070 XT
with PyTorch ROCm. Only the two middle score columns use matched sample
sizes and prompts. The last column covers complete splits. Scores are
percentages. The author did not publish paired item-level FP32 predictions
for this comparison.

| Task | Matched items | Author FP32 | RCO matched | RCO full split |
|---|---:|---:|---:|---:|
| HellaSwag | 1,000 | 50.60 | 48.40 | 50.58 (5,079/10,042) |
| ARC-Easy | 1,000 | 64.40 | 64.30 | 65.61 (1,559/2,376) |
| ARC-Challenge | 1,000 | 31.60 | 32.40 | 32.42 (380/1,172) |
| PIQA | 1,000 | 71.20 | 70.60 | 69.64 (1,280/1,838) |
| WinoGrande | 1,000 | 56.20 | 56.50 | 56.83 (720/1,267) |
| MMLU | 570 | 23.86 | 25.96 | 27.23 (3,823/14,042) |
| GSM8K | 100 | 15.00 | 11.00 | 9.70 (128/1,319) |
| HumanEval | 164 | 28.66 | 23.17 | 23.17 (38/164) |
| MBPP | 500 | 34.40 | 30.00 | 30.00 (150/500) |

The largest observed losses on matched samples were in code generation.
HumanEval solved nine fewer problems and MBPP solved 22 fewer. MMLU
remains near the 25% chance level. Small differences on subsets do not
establish an improvement.

* Zero-shot multiple choice uses character-normalized scores for HellaSwag
  and ARC-Challenge. WinoGrande scores the suffix. MMLU uses five examples
  per subject and micro accuracy. The matched set has 10 questions from
  each of 57 subjects.
* GSM8K uses greedy decoding and the last numeric answer. The author's
  five demonstrations are test problems 1–5. We scored 126/1,314 on the
  remaining problems and 2/5 on the first five using problems 6–10 as
  demonstrations. The combined score uses two example sets. The matched
  comparison uses only problems 6–105.
* HumanEval and MBPP use greedy pass@1, with zero and three examples
  respectively. Each solution ran in a separate offline Python container.
* On 65,024 next-token targets from 512 development windows, FP32
  perplexity was 14.89054 and RCO perplexity was 15.25201. Mean forward
  KL from FP32 was 0.028304 nats per target. These are development
  measurements. Long-context retrieval was not validated for this export.

See [benchmark results and hashes](https://huggingface.co/casanovalonso/Ember-2B-base-Trellis-LDLQ-RCO/blob/main/benchmarks.json) for the numerical
record. Generated code may be incorrect or unsafe. Review it before use.

## Format and provenance

The original 24-layer architecture has 23 routed blocks of 32 experts.
Per-expert LDLQ encodes 488 experts with 2-bit Trellis codes and a scale
per 64 weights. Another 248 experts use Q4_0. A 960-step binary adaptation
of [RCO](https://arxiv.org/abs/2605.00649) selected the allocation using
276,480 calibration positions with live routing. Routed projections average
3.008 bits per weight including scales. This is not the whole-model rate.
Both Engram tables use 4-bit affine rows. Other eligible matrices use
Q8_0 and the remaining tensors keep their original types.

The new packed representation changes the original weights and storage
layout. Credit goes to [Zihao Wu](https://huggingface.co/Liquor-06) for
Ember, [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)
for Trellis implementation ideas, and [llama.cpp](https://github.com/ggml-org/llama.cpp)
for GGML block formats. The original weights are licensed under Apache 2.0.
The external repositories retain their respective licenses.

File size is 1,068,075,203 bytes. SHA-256 is
`27b4342707fbfbbfd7cec037ee4da0dff53c750fc454429df2400abe4c9842ce`.
