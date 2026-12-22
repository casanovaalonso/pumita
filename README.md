# Quantizame Esta

Quantize a GGUF model on an AMD GPU using Vulkan, then serve the result with
the project's patched llama.cpp. The target platform is Windows x64.

On Qwen4-35B-A3B the default conversion reduced an existing Q4_K_M file from
36.08 to 25.30 GB. WikiText-2 perplexity increased by 26.40% and normalized
ARC-Challenge accuracy fell by 4.61 percentage points.
[See full-model benchmarks and limitations](docs/benchmarks.md).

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

We requantized the LM Studio community Q4_K_M text model with the default
Trellis2 encoder, without calibration. All 246 routed and shared expert
matrices across 41 stored blocks were converted. The remaining 666 tensors
were byte-identical. Both complete GGUF files ran in the patched llama.cpp reader.

| Model | Size (GB) | Perplexity | KL from Q4_K_M (nats per token) |
|---|---:|---:|---:|
| Q4_K_M reference | 36.08 | 4.97004 | 0 |
| Trellis2 from Q4_K_M | 25.30 | 5.84638 | 0.389281 |

The file was **29.88% smaller** and perplexity **increased by 17.63%**.
The [paired evaluation](results/trellis-amd/qwen4-35b-a3b-q4km-trellis2.json)
used 220 development documents, 55 per domain, and 27,940 scored targets.
Each model received the same 256-token windows with a fresh KV cache.
KL uses all 248,320 vocabulary entries. This comparison measures the additional
loss from requantizing Q4_K_M. There is no BF16 result for this model.

On the RX 9070 XT, the following settings worked with the exported file.
The environment variable avoids a cooperative matrix shader compilation error.

```powershell
$env:GGML_VK_DISABLE_COOPMAT_MAINTENANCE1 = "1"
.\build\amd-fork-serve\bin\llama-server.exe -m model-trellis2.gguf --host 127.0.0.1 --port 8080 --device Vulkan0 -ngl all --fit off --load-mode mmap --cpu-moe --moe-cache-mib 2048 --moe-cache-cpu-share 0 -c 256 -b 64 -ub 32 -np 1 --no-warmup
```
