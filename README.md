# Pumita · Qwen4 on AMD Radeon

Run **Qwen4-35B-A3B** locally on a 16 GiB Radeon. This project quantizes
the routed experts from BF16 and publishes two ready-to-use model files.
Our [Caldera fork](https://github.com/casanovaalonso/caldera) reads both
formats with the same HIP build and serves a local chat API.

**[Build and start chat](docs/qwen4-mtp.md)** · [Radeon results and other engines](docs/qwen4-radeon.md) ·
[Quality and methods](docs/qwen4-results.md#quality) · [Code and formats](#for-developers)

## Choose one model

**2.25 gives you more room for long prompts.** It also delivered the
fastest replies of the two packs in our short coding test. **2.75 tracks
BF16 more closely.** It reduced mean KL divergence by 35.25% and used
1.87 GiB more expert memory. The small gap on coding tasks is inconclusive.

| Complete download | Expert weights | Short code, end to end | First token at 65,536 input | HumanEval pass@1 |
| --- | ---: | ---: | ---: | ---: |
| [2.25 · H64](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/tree/main/mtp) · 25.32 GB | 8.44 GiB | **185.20 tok/s** | **11.10 s** | 139/164 |
| [2.75 · D275](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/tree/main/mtp) · 27.34 GB | 10.31 GiB | 128.94 tok/s | 18.47 s | 141/164 |

We ran three separate tests on one RX 9070 XT (16 GiB), Windows 11,
32 GiB of RAM and an SSD. The short code test used a development build
with DFlash2 and includes prompt processing plus 112 output tokens per
request after warmup. Long prompts use
direct generation and report the median of three lookups without prefix
reuse. HumanEval grades complete Python answers with calibrated MTP.
[See how we measured each column](docs/qwen4-radeon.md).

1. [Build the reader](docs/qwen4-amd-windows.md#prepare-the-build) for Windows and HIP 7.2.1.
   The recipe enables both `--exact-prefill` and `--d275-prefill` in one build.
2. [Download one model](docs/qwen4-mtp.md#download-one-pair) from `mtp/`.
   The tokenizer and draft layer are included. Only calibrated MTP needs
   the extra 216 MiB `cal.bin` file.
3. [Verify and start chat](docs/qwen4-mtp.md#verify-and-start-chat) with
   DFlash2 and `--prefill auto`. Open [localhost](http://127.0.0.1:8080/).
   The example starts with 1,024 context positions. Raise `$context` for
   longer conversations. The [automatic selector](docs/qwen4-amd-windows.md#automatic-prefill)
   adjusts the block size to the pack, decoder and available VRAM.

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

At 16K input, median prefill rose from 947 to **6,046 input tok/s** on
2.25 and from 935 to **5,903** on 2.75 when we switched from the earlier
256-token path to packed 4,096-token blocks. The reader preserves the
reduction order of 256-token windows. With less free VRAM, automatic
selection can choose a smaller block. [Block sizes and parity](docs/qwen4-radeon.md#choosing-a-prefill-block).

### Shared verifier on Radeon

| Pack | Direct | Embedded MTP | DFlash2 | DFlash2 decode only | DFlash2 board energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.25 | 98.01 | 159.66 | **185.20** | 261.15 | 1.47 J/token |
| 2.75 | 72.26 | 117.07 | **128.94** | 171.48 | 1.76 J/token |

The first three rates include prompt processing in the short coding test.
All speeds are output tokens/s. We ran six prompts three times per mode
on the local AU2 build with GPU board power monitoring.
Each pack produced the same token IDs across its three decoders. Board
energy excludes the rest of the PC. [Acceptance and verification cost](docs/qwen4-radeon.md#how-fast-will-a-reply-feel).

**Serving several users?** With speculation disabled, Tintero IQ3 led
the single-client comparison at 110.28 tok/s. Pumita 2.25 led at two
and four clients with 144.26 and 194.88 tok/s **in total**. A long prompt
could still delay a short reply by several seconds. The configurations
use different weight formats. With identical STQ3 weights, the fork
trailed upstream by 3.3–7.5% in this test.
[Caldera, Tintero, llama.cpp and Radiance on Windows](docs/qwen4-radeon.md#serving-one-or-more-users)
· [Measurement tables](results/qwen4-caldera/radeon/)
· [GPU profiling and limits](docs/qwen4-radeon-hardware.md).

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

On a separate, deduplicated set of 1,424 MMLU and ARC-Challenge questions,
2.25 scored **85.39%** and 2.75 **85.60%**. The same single-letter test
gave Tintero IQ3 85.96% and llama.cpp IQ3 86.38%. All six paired intervals
fell inside an exploratory ±3 percentage point margin. This comparison
covers one-token answers. [Question selection and uncertainty](docs/qwen4-radeon.md#how-close-was-answer-quality).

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
