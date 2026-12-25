# Quantizame Esta

## Qwen4 for AMD HIP

[Qwen4 D275](experiments/trellis_hip/QWEN_D275.md) uses per-expert
H64 and scalar Q4 projections at 2.75 bits per routed weight. Use the
[mixed reader](https://github.com/casanovaalonso/caldera/tree/374cd6670a7bfdaaecdc72fb30dbb2bde7bf3f5d)
and the [D275 pack](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera/blob/main/Qwen4-H64-Mixed-3x275.basalt)
(27.34 GB). On one RX 9070 XT the direct-read configuration generated
93.39 tokens/s on four fixed development prompts. See the guide for
input hashes, timings, quality results and memory limitations.

Start with the [Windows H64 build and validation guide](experiments/trellis_hip/QWEN_H64_WINDOWS.md)
for Caldera, HIP 7.2, the BF16 encoder and the portable five-request regression.

For uniform H64, download [Qwen4-35B-A3B Trellis H64](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera)
for the [Caldera fork](https://github.com/casanovaalonso/caldera/tree/89631f5c44d253d16bfc7ec3ed37cac9829b7625).
The 25.32 GB file uses circular Trellis at 2.25 bits per routed expert
weight. It needs the fork and its pinned level table. The model card
includes Windows build and usage instructions. This format is incompatible
with llama.cpp and the GGUF workflow below.

Use HIP 7.2.1 and the mixed reader revision above for the current
Windows build. Earlier 7.2 builds failed the uniform HIP 6.4 regression.
See the [five-request check](experiments/trellis_hip/QWEN_H64_SERVE.md#five-request-regression)
for the rounding fix and verification procedure.

### Historical uniform results on HIP 6.4

On an RX 9070 XT, H64 generated **92.58 tokens/s** versus **75.27** for
Caldera STQ (+23.0%) across four prompts with 512 generated tokens each.
STQ processed the input faster (109.56 vs 101.41 tokens/s). The third
prompt accounted for 61% of the decode time saved.

See the [controlled speed comparison](experiments/trellis_hip/QWEN_DECODE_512.md),
[paired task results](experiments/trellis_hip/QWEN_MIXED.md)
and [separate BF16 fidelity measurements](experiments/trellis_hip/QWEN_CALDERA_RUN.md).

### H64 frequency profile

The [frequency profile](results/qwen4-caldera/h64-frequency.prof) changes
expert placement without changing the model file. On one RX 9070 XT,
the [corrected Caldera reader](https://github.com/casanovaalonso/caldera/commit/89631f5c44d253d16bfc7ec3ed37cac9829b7625) generated
**100.21 tokens/s with frequency ordering versus 96.89 with the shipped
order** across 32 prompts (+3.43%, paired 95% interval +1.99% to +4.77%).
All 135,168 greedy IDs matched the references. Code and math gained while
English and Spanish lost speed on average.

The HIP 7.2 validation launcher uses frequency by default. The results above were obtained with HIP 6.4. From the Caldera
root, append `--expert-profile data/profiles/qwen4-h64-frequency.prof`
to the H64 engine command. Omit the argument for the shipped order.
See the [placement study](experiments/trellis_hip/QWEN_PLACEMENT.md)
for the earlier parity failure, replay and per-prompt results.

## GGUF for Vulkan

Quantize a GGUF model on an AMD GPU using Vulkan, then serve the result with
the project's patched llama.cpp. The target platform is Windows x64.

On Qwen4-35B-A3B the default conversion reduced an existing Q4_K_M file from
36.08 to 25.30 GB. WikiText-2 perplexity increased by 26.40% and normalized
ARC-Challenge accuracy fell by 4.61 percentage points.
[See full-model benchmarks and limitations](docs/benchmarks.md).

A separate [Qwen4 experiment](#qwen4-35b-a3b-results-moe) reduced the
perplexity gap from 18.92% to 8.38% on 512 paired documents by combining
LDLQ calibration with original shared experts.

## Credits

We thank the [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)
team for its work on 4,096-state trellises and the decoding techniques we adapted
from its CUDA runtime. The [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp)
contributors provide the GGUF format, inference engine and HTTP server.
Our work brings these ideas together on AMD GPUs through a Vulkan encoder
and a patched llama.cpp reader with CPU and Vulkan decoding.
See the [third-party notices](THIRD_PARTY_NOTICES.md) for source revisions and licenses.

## First installation

Install Git, Python 3.12, Visual Studio C++ Build Tools with CMake and Ninja,
the Vulkan SDK (tested with 1.4.335.0), and a Vulkan-capable AMD driver.
In an x64 Developer PowerShell, run these commands once in a fresh checkout.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts\setup_gguf.py
```

Setup fetches the pinned llama.cpp revision, applies both project patches under
`build/reader`, checks the source inventory and builds the HTTP server. If
you already have a clone containing that commit, append
`--repository ..\llama.cpp` to use it as the Git source. The original clone
is left untouched. The first conversion builds the Vulkan encoder locally.

## Quantize and serve

Preview a single GGUF from the repository root. This checks tensor eligibility
and estimated disk use without compiling, loading the GPU or writing a model.
The output size uses the input metadata size, so small differences are possible.

```powershell
.\quantize.cmd model.gguf --dry-run
```

Convert the model. CMake checks the local encoder and shaders for changes.

```powershell
.\quantize.cmd model.gguf
```

The command writes `model-trellis2.gguf`. **Trellis2** is our internal name
for a 2-bit trellis format with 4,096 possible states. An earlier prototype
used 64 states. The [default encoder](shaders/trellis_encode.comp) keeps four
candidate paths at each step.

After a signed Hadamard transform, each block of 64 feed-forward weights uses
16 bytes of symbols and a 2-byte scale. That works out to 2.25 bits per encoded
weight. The file also contains metadata and unchanged tensors.

Use **the patched llama-server** built above.
The output uses experimental GGML type 142 and requires a reader that implements
this Trellis2 layout.

```powershell
.\build\amd-fork-serve\bin\llama-server.exe -m model-trellis2.gguf --host 127.0.0.1 --port 8080
```

Send a completion request.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/completion -Method Post -ContentType application/json -Body '{"prompt":"The capital of France is","n_predict":8,"temperature":0}'
```

## Optional LDLQ calibration

For activation-aware error compensation, supply a UTF-8 text file containing
one calibration sample per line. Keep evaluation samples separate. Run this
to produce a separate calibrated file.

```powershell
.\quantize.cmd model.gguf --calibration samples.txt -o model-ldlq.gguf --dry-run
.\quantize.cmd model.gguf --calibration samples.txt -o model-ldlq.gguf
```

LDLQ uses input correlations to compensate for earlier quantization errors.
It requires additional CPU time and memory. Compare both outputs on held-out
data before choosing a variant for deployment.
The CPU collector uses the first 256 tokens per line, including special tokens.
It stores raw FP32 activations temporarily beside the output. Memory for the
second moment grows quadratically with the input width. Routed experts share
one moment per projection. Start with a bounded calibration file.
The disk check budgets all 256 tokens for each nonblank line and includes
every active expert slot. It can reject short samples that would actually fit.
On the Qwen4 model above, 100 lines budget 162.16 GiB for activations alone.

## Input contract and checks

Use one unsplit little-endian GGUF. Supported FFN input types are F32, F16,
BF16, Q8_0, Q4_K, Q6_K and MXFP4 with widths divisible by 64. Requantizing compressed
weights can lose additional information. Existing Trellis2 tensors, attention,
embeddings, routers and the output head are copied unchanged. Existing files
are never replaced. Use `-o` to choose another output.

Run the HTTP smoke test against an exported model with the following command.

```powershell
.\.venv\Scripts\python.exe tests\serve_gguf.py model-trellis2.gguf
```

## Qwen3-8B results

**[FisherPilot](tools/quant_amd/fisher.py)** is our experimental mixed-precision
configuration for Qwen3-8B. We used squared gradients from the BF16 model
to estimate how much each matrix's quantization error would affect next-token
prediction. We assigned Q4_0 to the six feed-forward matrices with the largest
estimated benefit and Trellis2 to the remaining 102.

The table reports complete-model measurements from that research build.
The standard command above does not apply FisherPilot.

| Complete model | Perplexity | KL from BF16 (nats per token) |
|---|---:|---:|
| Qwen3-8B BF16 | 6.60548 | 0 |
| Qwen3-8B FisherPilot | 8.71844 | 0.449896 |

Both models were evaluated on the same 256 development documents covering English prose, math, code and Spanish prose (32,512 scored tokens). Lower is better for both metrics. KL compares next-token probabilities. The KV cache was reset for each document.

[Raw measurements](docs/validacion-amd/m05-tres-semillas-20261221.json) use the label A0 for FisherPilot. See the [evaluation code](tests/qwen3_logits.cpp).

## Qwen4-35B-A3B results (MoE)

We started with the LM Studio community Q4_K_M text model. The best result
came from **calibrating routed experts with LDLQ and keeping shared experts
at their original GGUF precision**. Shared experts contribute to every token.
Keeping them cost 42 MB more than the default conversion.

| Full text model | File size (GB) | Perplexity ↓ | KL from Q4_K_M ↓ |
|---|---:|---:|---:|
| Q4_K_M reference | 36.08 | 5.029 | 0 |
| Trellis2, default command | 25.30 | 5.980 | 0.3879 |
| Trellis2 + LDLQ | 25.30 | 5.618 | 0.3119 |
| Trellis2 + original shared experts | 25.34 | 5.562 | 0.3244 |
| **LDLQ + original shared experts** | **25.34** | **5.450** | **0.2825** |

The combined model was **29.77% smaller than Q4_K_M** with **8.38% higher
perplexity**. Compared with the default conversion, it reduced forward KL
by 27.18%. All rows use the same 512 development documents and 65,024 scored
tokens. KL is in nats per token. We used 262,144 separate calibration tokens.

The combined configuration is experimental. The default command converts
both routed and shared experts. The calibration flag alone does not reproduce
the combined model. Only the default conversion and Q4_K_M have WikiText-2
and ARC-Challenge scores here.

[Paired measurements and confidence intervals](results/trellis-amd/qwen4-35b-ldlq-shared.json)
· [Benchmark methods and larger default run](docs/benchmarks.md)

### How this differs from LookAtMyQuant

Both projects use 4,096-state trellises. Our focus is Windows, AMD Vulkan
and GGUF inference through a patched llama.cpp. The comparison below uses
our combined variant and LookAtMyQuant's Qwen4 v4 14.0 GB release.

| Feature | Quantizame Esta | LookAtMyQuant |
|---|---|---|
| Starting weights | Already quantized Q4_K_M GGUF | Original BF16 weights |
| Routed experts | Fixed 2.25 bits per weight | Average 2.97 for gate/up and 3.08 for down |
| Precision allocation | Shared experts kept at source precision | Eight groups per layer by routing frequency, optimized jointly under a memory budget |
| N-gram embedding table | Original Q5_0, 14.08 GB | Mixed precision, 6.88 GB |
| Total on disk | 25.34 GB | 21.94 GB |

The n-gram table stores learned vectors for short token sequences. Compressing
it gives LookAtMyQuant room to spend more bits on experts while shipping a
smaller file. Its **14.02 GB** figure refers to GPU memory. See the upstream
[model card](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB#method), [weight manifest](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB/blob/d2f4ea24f367a4df92e0f80ac558c3ccaba182fc/manifest.json)
and [table layout](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB/blob/d2f4ea24f367a4df92e0f80ac558c3ccaba182fc/ple_ngram_meta.json).

We cannot rank quality from these numbers. LookAtMyQuant measures KL against
BF16 on long reasoning traces. We measure the additional change from Q4_K_M
on 256-token windows.

### What remains to be tested

- Repeat the combined run from BF16 to isolate the cost of requantization.
- Run WikiText-2 and ARC-Challenge on the combined model and expose it through the public CLI.
- Compare both projects with the same reference, inputs, context and memory budget.
  Measure quality, peak RAM and VRAM, prompt processing and generation speed separately.

On the RX 9070 XT, the following settings worked with the default export.
The environment variable avoids a cooperative matrix shader compilation error.

```powershell
$env:GGML_VK_DISABLE_COOPMAT_MAINTENANCE1 = "1"
.\build\amd-fork-serve\bin\llama-server.exe -m model-trellis2.gguf --host 127.0.0.1 --port 8080 --device Vulkan0 -ngl all --fit off --load-mode mmap --cpu-moe --moe-cache-mib 2048 --moe-cache-cpu-share 0 -c 256 -b 64 -ub 32 -np 1 --no-warmup
```

## Ember 2B research results

We evaluated the complete experimental checkpoint on 512 development windows
(65,024 next-token predictions). All compressed variants use 4-bit n-gram
tables. The mixed variants promote 248 of 736 routed experts to Q4_0.

| Variant | Routed bits per weight | Perplexity | KL from FP32 (nats) |
|---|---:|---:|---:|
| Original FP32 | 32 | 14.8905 | 0 |
| Uniform LDLQ | 2.250 | 16.1160 | 0.08563 |
| Random mixed | 3.008 | 15.5800 | 0.05111 |
| Importance mixed | 3.008 | 15.4300 | 0.04180 |

The importance-selected checkpoint occupies 1.068 GB on disk. Its KL was
18.22% lower than one random allocation at the same payload size. The
research loader decodes weights to FP32 for evaluation on AMD ROCm.
The public GGUF converter and llama.cpp do not support this Ember format.

[Full experiment and replay](docs/validacion-amd/ember-ldlq.md) ·
[N-gram table controls](docs/validacion-amd/ember-engram.md) ·
[Per-window results](results/trellis-amd/ember-full-dev.json)

## Experimental HIP encoder

The [Windows HIP lab](experiments/trellis_hip/README.md) contains the
matrix encoder, CPU checks and reproduction commands. Its [circular
Viterbi experiments](experiments/trellis_hip/QUALITY.md) use a different
decoder from the public GGUF path. They measure isolated expert layers.
The default converter output format is unchanged.

The [Qwen4 Caldera report](experiments/trellis_hip/QWEN_CALDERA_RUN.md)
compares two readers on the same full H64 model. The fused reader reached
98.32 tokens/s versus 15.60 on four prompts on an RX 9070 XT. Three of
four continuations changed. The report separately tracks the partial
BF16, STQ and H64 comparison using the original and direct readers.
