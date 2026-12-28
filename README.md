# Pumita · MoE quantization for AMD Radeon

## Run a local Windows kit

This is a **development build** for Windows 11 x64, a Radeon RX 9070 XT,
32 GiB of RAM, ROCm/HIP SDK 7.2.1, CPython 3.12 x64 and PowerShell 7.3+.
Extract a trusted [Windows kit](docs/pumita-windows.md). From the folder
containing `setup.ps1`, set the SDK path and check your system before
selecting a download.

```powershell
./setup.ps1 -Sdk 'C:\SDKs\ROCm 7.2.1'
./pumita.cmd doctor
./pumita.cmd models
```

For Qwen4, choose `qwen4:2.25` (23.58 GiB) or `qwen4:2.75` (25.46 GiB).
Run `./pumita.cmd install qwen4:2.75` to select the second pack. Then run
`./pumita.cmd verify` and `./pumita.cmd chat`. The current chat profile uses
1,024 positions. Both packs still require full release validation.
To try quantization without downloading weights, start with the
[eight-expert example](docs/pumita-windows.md#i-want-to-quantize-experts).

## What Pumita does

Pumita compresses the matrices of routed experts in mixture-of-experts (MoE) models.
Choose uniform H64, allocate Q4 by calibration frequency or provide an explicit
per-projection plan. The Python library handles geometry and storage decisions.
HIP 7.2.1 encodes the weights. The Caldera fork is an optional export and
inference target for Qwen4.

**[Quantize an example](docs/pumita-quickstart.md)** · **[Use a Windows kit](docs/pumita-windows.md)** ·
[Build from source](docs/pumita-build.md) · [Architecture](docs/pumita-architecture.md) ·
[Reproduce the checks](docs/pumita-validation.md)

## Try the planner

From a checkout in a Python 3.12 environment, run these CPU-only commands.
The example generates its own routed activations. It does not download weights.

```powershell
python -m pip install .
pumita example demo
pumita calibrate demo --output stats.json
pumita plan stats.json --bpw 2.75
```

The example plans eight experts in **270,336 raw bytes**. The
[walkthrough](docs/pumita-quickstart.md) continues on GPU and shows how to
verify and resume a job. New architectures can provide arrays or implement a
[model adapter](docs/pumita-architecture.md). Geometry is configurable across
models, with a common shape across layers of a given model.

## Supported inputs

| Source | Routed projections | Output |
| --- | --- | --- |
| [Qwen4-35B-A3B BF16](docs/pumita-qwen4.md) | Gate, up and down with SwiGLU | Expert archive and optional Caldera pack |
| [Mistral 5 Nano preview](docs/pumita-mistral5-nano.md) | MXFP4 up and down with clamped squared ReLU | Experimental expert archive, requires external teacher captures |
| [NumPy arrays](docs/pumita-architecture.md#array-interchange) | SwiGLU, variable geometry | Expert archive |

Only Qwen4 has a complete inference path here. Mistral needs a separate runtime
and quality validation. This is an alpha.
The hardware target is Windows x64 with one Radeon RX 9070 XT (gfx1201).

## Run Qwen4 instead

With a prepared environment and a trusted H64 build of
[Caldera](https://github.com/casanovaalonso/caldera), register one model,
run the regression and open the local web UI.

```powershell
pumita install 2.75 --caldera ../caldera
pumita verify
pumita chat
```

On later launches use just `pumita chat`. Pass `--file PATH` at install
time to reuse an existing model. For the SDK, server dependencies and
manual build steps see the [Windows guide](docs/qwen4-amd-windows.md).
The [kit instructions](docs/pumita-windows.md) apply to an extracted
development bundle. No public binary release is required to build from source.

## Choose one model

| Pack | Routed bits/weight | File size | When to choose it |
| --- | ---: | ---: | --- |
| [Pumita 2.25 Â· H64 uniform](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/blob/main/Qwen4-35B-A3B-Pumita-2.25bpw.basalt) | 2.25 | 25.32 GB | Start here for the smaller download and more VRAM headroom. |
| [Pumita 2.75 Â· D275 mixed](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/blob/main/Qwen4-35B-A3B-Pumita-2.75bpw.basalt) | 2.75 | 27.34 GB | Spend 2.02 GB more on higher precision for frequently used experts. It tracked BF16 more closely in our tests. |

Already have H64 or D275? [The migration table](docs/qwen4-amd-windows.md#existing-installations)
maps the old filenames to Pumita. The weights and checksums are unchanged.

Both packs contain the tokenizer. To run one, you need neither the original BF16
checkpoint nor calibration data. The [Windows guide](docs/qwen4-amd-windows.md)
builds the reader, checks the download, runs a short regression and sends a
text request to `http://127.0.0.1:8080/v1/chat/completions`.

## Why this works on a 16 GiB card

Qwen4 selects a few experts for each token. On a card with limited VRAM,
moving whole expert matrices from system RAM during generation can be
expensive. We compress the three projections of each expert so all 10,240
experts can stay on the GPU at short context. The reader decodes weights
inside HIP kernels. The large per-layer embedding table (PLE) stays on
the SSD with `--ple-io direct`. **File size, expert storage and total VRAM
use are different quantities.**

- **Uniform H64** stores 64 weights in 18 bytes, including their scale.
  That gives 18 Ã— 8 / 64 = 2.25 bits per routed weight and 8.44 GiB of experts.
- **D275** spends extra bits where calibration recorded more traffic. Per layer,
  128 experts stay in H64, 96 use four-bit down projections, and 32 use four
  bits for all three projections. Expert storage rises to 10.31 GiB.
  The live router still chooses the experts for every token.

[Caldera](https://github.com/yassinsolim/caldera) supplies the AMD inference
engine, cache, tokenizer and server. [This fork](https://github.com/casanovaalonso/caldera)
adds H64 and mixed-format loading, validation and execution. STQ uses
Caldera's separate PAIR1 format. A stock STQ build or a GGUF reader cannot
open these H64 packs.

## What we measured

Windows x64, RX 9070 XT (16 GiB), 32 GiB host RAM, ROCm/HIP 7.2.1.
The comparison below uses the same development inputs for all three models.
Lower perplexity and lower divergence from BF16 are better.

| Pack | Perplexity | KL from BF16 (nats) | MMLU subset |
| --- | ---: | ---: | ---: |
| H64 uniform | 4.99997 | 0.16817 | 369/456 |
| D275 mixed | 4.97541 | 0.10889 | 372/456 |
| Caldera STQ | 4.94361 | 0.07902 | 373/456 |

D275 narrowed the gap to STQ on 8,128 scored positions. One answer on a
reused subset cannot establish equal quality. On four short prompts D275
generated **93.39 tokens/s** with direct PLE reads, or **76.00 tokens/s**
including prompt time. This was an earlier development build, with no
speculative decoding. The timing study had memory pressure and an incomplete
STQ run. See the [protocol](experiments/trellis_hip/QWEN_D275.md#development-measurements)
and [raw metrics](results/qwen4-caldera/d275.json) before comparing speeds.

The validated
starting point is 1,024 tokens of context and one active user. Other GPUs,
longer contexts and concurrent requests need their own checks.

## For developers

| Task | Start here |
| --- | --- |
| Prepare the Qwen4 adapter | [BF16 snapshot and teacher inputs](docs/pumita-qwen4.md) |
| Understand and reproduce the new tests | [Validation guide](docs/pumita-validation.md) |
| Reproduce the HIP build and CPU/GPU checks | [Windows engineering guide](experiments/trellis_hip/QWEN_H64_WINDOWS.md) |
| Quantize from BF16 | [Uniform encoder](experiments/trellis_hip/QWEN_H64_WINDOWS.md#generate-the-routed-experts) Â· [D275 precision policy](experiments/trellis_hip/QWEN_H64_MIXED.md) |
| Diagnose an output mismatch | [Uniform regression](experiments/trellis_hip/QWEN_H64_SERVE.md#five-request-regression) Â· [D275 regression](experiments/trellis_hip/QWEN_D275.md) |
| Study expert placement independently of precision | [Profile experiments and parity history](experiments/trellis_hip/QWEN_PLACEMENT.md) |
| Revisit other models and backends | [GGUF, Vulkan, Qwen3 and Ember archive](docs/legacy-experiments.md) Â· [HIP research](experiments/trellis_hip/README.md) |

The root `quantize.py` and `quantize.cmd` belong to the older GGUF workflow.
Use the HIP guides above for these two releases. See [third-party notices](THIRD_PARTY_NOTICES.md)
for attribution and the [pack license](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/blob/main/LICENSE).
