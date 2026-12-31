# Pumita · Qwen4 on AMD Radeon

[Paired release candidate for Windows](docs/qwen4-release.md) ·
Versioned sources, strict expert placement, hardware checks and rollback.

Run **Qwen4-35B-A3B** locally on a 16 GiB Radeon. This project quantizes
the routed experts from BF16 and publishes two ready-to-use model files.
Our [Caldera fork](https://github.com/casanovaalonso/caldera) reads both
formats with the same HIP build and serves a local chat API.

**[Build and start chat](docs/qwen4-mtp.md)** · [Quality and speed](docs/qwen4-results.md) ·
[Use an original file](docs/qwen4-amd-windows.md) · [Code and formats](#for-developers)

## Choose one model

| Goal | Complete download | Expert storage | Starting configuration on RX 9070 XT |
| --- | --- | ---: | --- |
| Lower first-token latency | [2.25 · H64](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/tree/main/mtp) · 25.32 GB | 8.44 GiB | DFlash2 and optional `--exact-prefill` |
| Closer match to BF16 | [2.75 · D275](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/tree/main/mtp) · 27.34 GB | 10.31 GiB | DFlash2 and optional `--d275-prefill` |

1. [Build the reader](docs/qwen4-amd-windows.md#prepare-the-build) for Windows and HIP 7.2.1.
   The [prefill build options](docs/qwen4-results.md#prefill) are independent and off by default.
   Use `--exact-prefill` for 2.25 and `--d275-prefill` for 2.75. Both can be enabled in one build.
2. [Download one model](docs/qwen4-mtp.md#download-one-pair) from `mtp/`. Each includes
   the tokenizer. Only calibrated MTP needs the extra 216 MiB bank.
3. [Verify and start chat](docs/qwen4-mtp.md#verify-and-start-chat) with one user,
   1,024 tokens of context and prefill blocks of 256. Open [localhost](http://127.0.0.1:8080/).

**Writing code with 2.75?** With mapped experts and DFlash2, the new reader
cut the median wait for the first token from **1,985.8 to 283.5 ms** across
164 HumanEval prompts on one RX 9070 XT. All generated IDs matched.
[Compare decoders and memory use](docs/qwen4-d275.md) or try the
[optional 64K profile](docs/qwen4-d275.md#long-prompts) for a single
conversation. The long profile uses direct generation and has little
memory headroom on a 32 GiB PC.

Already have a file from the root of either model repository?
[Keep using it](docs/qwen4-amd-windows.md#existing-installations).
The rebuilt `mtp/` variants have separate checksums.

## Why this works on a 16 GiB card

Qwen4 selects a few experts for each token. On a card with limited VRAM,
moving whole expert matrices from system RAM during generation can be
expensive. We compress the three projections of each expert so all 10,240
experts can stay on the GPU at short context. The reader decodes weights
inside HIP kernels. The large per-layer embedding table (PLE) stays on
the SSD with `--ple-io direct`. **File size, expert storage and total VRAM
use are different quantities.**

- **Uniform H64** stores 64 weights in 18 bytes, including their scale.
  That gives 18 × 8 / 64 = 2.25 bits per routed weight and 8.44 GiB of experts.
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

On the RX 9070 XT, the new 2.25 prefill reduced the median wait for the
first token by **85%** with DFlash2. Across 164 HumanEval tasks, total
request time fell from 368.47 to 83.05 seconds. All output tokens matched.
Very short prompts benefit much less. See [measurements and build checks](docs/qwen4-results.md#prefill).

### Shared verifier on Radeon

For the separate five-task streaming test, DFlash2 led on 2.25 at
**292.11 tok/s** and calibrated MTP led on 2.75 at **241.31 tok/s**.
These rates exclude prefill. [Compare all three decoders](docs/qwen4-results.md#decoding).

### Quality

| Qwen4-35B-A3B | Routed bpw | KL from BF16 ↓ | Perplexity ↓ | HumanEval pass@1 ↑ | MMLU subset ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 16 | 0 | 4.88856 | — | — |
| Pumita H64 | 2.25 | 0.16817 | 4.99997 | 139/164 (84.76%) | 369/456 (80.92%) |
| Pumita D275 | 2.75 | 0.10889 | 4.97541 | 141/164 (85.98%) | 372/456 (81.58%) |
| Caldera STQ | 3.038 | 0.07902 | 4.94361 | — | 373/456 (81.80%) |

KL is in nats. Perplexity and KL share 8,128 scored positions. MMLU covers
eight questions per subject. HumanEval uses a separate greedy run on the
rebuilt packs. A dash marks an unavailable result. The small differences in
task counts are inconclusive. [Methods, external comparisons and evidence](docs/qwen4-results.md#quality).

## For developers

| Task | Start here |
| --- | --- |
| Enable or inspect exact prefill | [Build switch](experiments/trellis_hip/build_qwen_caldera.py) · [Caldera kernel and proof](https://github.com/casanovaalonso/caldera/blob/main/docs/model-file/trellis-h64-prefill.md) |
| Reproduce the HIP build and CPU/GPU checks | [Windows engineering guide](experiments/trellis_hip/QWEN_H64_WINDOWS.md) |
| Quantize from BF16 | [Uniform encoder](experiments/trellis_hip/QWEN_H64_WINDOWS.md#generate-the-routed-experts) · [D275 precision policy](experiments/trellis_hip/QWEN_H64_MIXED.md) |
| Diagnose an output mismatch | [Uniform regression](experiments/trellis_hip/QWEN_H64_SERVE.md#five-request-regression) · [D275 regression](experiments/trellis_hip/QWEN_D275.md) |
| Study expert placement independently of precision | [Profile experiments and parity history](experiments/trellis_hip/QWEN_PLACEMENT.md) |
| Revisit other models and backends | [GGUF, Vulkan, Qwen3 and Ember archive](docs/legacy-experiments.md) · [HIP research](experiments/trellis_hip/README.md) |

The root `quantize.py` and `quantize.cmd` belong to the older GGUF workflow.
Use the HIP guides above for these two releases.

## License

Pumita's original code uses the [MIT License](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) for other components.
The [2.25](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/blob/main/LICENSE)
and [2.75](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/blob/main/LICENSE)
Qwen4 model packs use Apache 2.0.
