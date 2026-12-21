# Quantizame Esta

Quantize a GGUF model on an AMD GPU using Vulkan, then serve the result with
the project's patched llama.cpp. The target platform is Windows x64.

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

From the repository root, run the following command with a single GGUF file.

```powershell
.\quantize.cmd model.gguf
```

The command writes `model-trellis2.gguf`. It applies a signed Hadamard transform
and Trellis2 encoding to selected feed-forward weights. Each group of 64 encoded
weights uses 18 bytes, or 2.25 bits per weight. The file also contains the
original model metadata and unconverted tensors, so its overall size depends
on the architecture.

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
in place of the first command so the output path is free.

```powershell
.\quantize.cmd model.gguf --calibration samples.txt -o model-ldlq.gguf
```

LDLQ uses input correlations to compensate for earlier quantization errors.
It requires additional CPU time and memory. Compare both outputs on held-out
data before choosing a variant for deployment.
The CPU collector uses the first 256 tokens per line, including special tokens.
It stores raw FP32 activations temporarily beside the output. Memory for the
second moment grows quadratically with the input width. Routed experts share
one moment per projection. Start with a bounded calibration file.

## Input contract and checks

Use one unsplit little-endian GGUF. Supported FFN input types are F32, F16,
BF16, Q8_0 and MXFP4 with widths divisible by 64. Requantizing compressed
weights can lose additional information. Existing Trellis2 tensors, attention,
embeddings, routers and the output head are copied unchanged. Existing files
are never replaced. Use `-o` to choose another output.

Run the HTTP smoke test against an exported model with the following command.

```powershell
.\.venv\Scripts\python.exe tests\serve_gguf.py model-trellis2.gguf
```

## Qwen3-8B results

These are full-model measurements from a research build. FisherPilot quantized the feed-forward matrices with mixed precision. The standard command above does not reproduce this profile.

| Complete model | Perplexity | KL from BF16 (nats per token) |
|---|---:|---:|
| Qwen3-8B BF16 | 6.60548 | 0 |
| Qwen3-8B FisherPilot | 8.71844 | 0.449896 |

Both models were evaluated on the same 256 development documents covering English prose, math, code and Spanish prose (32,512 scored tokens). Lower is better for both metrics. KL compares next-token probabilities. The KV cache was reset for each document.

[Raw measurements](docs/validacion-amd/m05-tres-semillas-20261221.json) use the label A0 for FisherPilot. [Evaluation code](tests/qwen3_logits.cpp) and [third-party notices](THIRD_PARTY_NOTICES.md) are included.
