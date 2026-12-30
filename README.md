# Pumita · Qwen4 on AMD Radeon

Run **Qwen4-35B-A3B** locally on a 16 GiB Radeon. This project quantizes
the routed experts from BF16 and publishes two ready-to-use model files.
Our [Caldera fork](https://github.com/casanovaalonso/caldera) reads both
formats with the same HIP build and serves a local chat API.

**[Install and chat on Windows](docs/qwen4-amd-windows.md)** ·
[Pumita 2.25 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) · [Pumita 2.75 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) ·
[Decode benchmarks](#shared-verifier-on-radeon) · [Quality measurements](experiments/trellis_hip/QWEN_D275.md#development-measurements)

**[Run DFlash2 or calibrated MTP](docs/qwen4-mtp.md)** · Choose this
download for the shared verifier measurements below. Both versions
are prebuilt. There is no need to download the original pack as well.

## Choose one model

| Pack | Routed bits/weight | File size | When to choose it |
| --- | ---: | ---: | --- |
| [Pumita 2.25 · H64 uniform](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/blob/main/Qwen4-35B-A3B-Pumita-2.25bpw.basalt) | 2.25 | 25.32 GB | Start here for the smaller download and more VRAM headroom. |
| [Pumita 2.75 · D275 mixed](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/blob/main/Qwen4-35B-A3B-Pumita-2.75bpw.basalt) | 2.75 | 27.34 GB | Spend 2.02 GB more on higher precision for frequently used experts. It tracked BF16 more closely in our tests. |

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

### Shared verifier on Radeon

| Pumita | Plain | Calibrated MTP | DFlash2 | DFlash2, 512 new tokens |
| --- | ---: | ---: | ---: | ---: |
| 2.25 | 121.03 | 243.28 | **292.11** | 235.50 |
| 2.75 | 116.16 | **241.31** | 227.55 | 206.99 |

Tokens/s on one RX 9070 XT, Windows, HIP 7.2.1, FP16 KV, context 1,024
and all 10,240 expert slots populated. Each rate averages two fresh
processes. The first three columns measure streaming after the first
token on the five Qwen4-HIP tasks. The last measures engine decode on
four fixed 128-token inputs. Both tests exclude prefill.

We used the complete `mtp/Pumita-*-official-MTP.basalt` file in all modes.
Only calibrated MTP needs `cal.bin`. For DFlash2 select
`--spec 8 --drafter dflash2 --suffix-draft 0` with the bank unset.
All 120 short responses matched the reference token IDs for their pack.

Compared with the [resident reader](https://github.com/casanovaalonso/caldera/tree/44eaaf034919fb7fe592de62afea86c969d4f1e2),
DFlash2 gained 10.53 tok/s on 2.25 in the short test. On 2.75 it lost
13.53 tok/s, with wide variation between controls. A second test in
reverse order was nearly flat (+0.22%). Start with DFlash2 for 2.25
and calibrated MTP for 2.75 on this setup.

[Launch and replay](docs/qwen4-mtp.md#choose-a-decoder) ·
[Timings and token hashes](results/qwen4-caldera/shared-verify.json) ·
[Caldera implementation and native benchmarks](https://github.com/casanovaalonso/caldera/blob/dadebf8f428ba0d88175a63fa46690981017ae3a/docs/model-file/trellis-h64-verify.md)

### Earlier reader with the serial MTP fix

| Pack | Plain tok/s | Built-in MTP tok/s | Gain in tok/s | Drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 106.77 | **165.57** | +58.79 | 359/516 (69.57%) |
| Pumita 2.75 | 107.76 | **167.61** | +59.85 | 342/495 (69.09%) |

These are local RX 9070 XT results with the paired H64 kernel and the
serial MTP state fix. We ran the five Qwen4-HIP tasks once per mode,
greedy, with natural stopping, context 1,024 and all experts resident.
Rates exclude prefill, the first visible token and stop IDs. Gains use
unrounded rates. Every generated ID matched plain decoding within each pack.

Use `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0` for this
test. Both downloads already contain a drafter. Rebuilding the MTP
layer from Qwen BF16 and loading a separately calibrated H64 bank
gave **195.23** and **208.51 tok/s** respectively in the same check.
The [ready-to-run MTP downloads](docs/qwen4-mtp.md)
include the complete rebuilt model and a separate 216 MiB bank.
See [commands, hashes, acceptance and held-out results](experiments/trellis_hip/QWEN_MTP.md).

### Earlier five-task measurements before the serial MTP fix

| Pack | Plain tok/s | MTP tok/s | Gain in tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 106.39 | **124.07** | +17.68 | +16.6% |
| Pumita 2.75 | 107.71 | **136.28** | +28.57 | +26.5% |

The [Qwen4-HIP prompt replay](experiments/trellis_hip/QWEN_LIVE.md)
uses three fresh processes per mode on the RX 9070 XT. Median stream
rates exclude prefill, the first token and stop IDs. MTP preserved
all output IDs within each pack. Including prefill, MTP delivered
**86.18** visible tok/s for 2.25 and **75.57** for 2.75.
The fixed-length test below contains repeated output and overstates
the MTP gain for this earlier build.

A [separate MTP comparison](experiments/trellis_hip/QWEN_LIVE.md#reusing-h64-weights-across-two-tokens)
tested an updated Caldera kernel that shares H64 weights across pairs
of tokens routed to the same expert. With matching outputs it raised
2.25 from 123.90 to **140.96 tok/s** and 2.75 from 135.46 to
**145.86 tok/s**. The build in the table above predates this change.

### Earlier fixed-length regression on RX 9070 XT

Qwen4-35B-A3B on Windows 11, RX 9070 XT (gfx1201, 16 GiB), 32 GiB RAM,
HIP 7.2.1 and the same Caldera build. Rates are output tokens/s during
decode. Each cell pools two launches with four greedy requests each
(128 tokens in, 512 out), one at a time, with direct PLE reads.

| Pack | Speculation off | MTP (spec 8) | Gain in tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 · H64 | 108.44 | **150.16** | +41.72 | +38.5% |
| Pumita 2.75 · D275 | 108.15 | **182.22** | +74.07 | +68.5% |

**MTP matched every greedy output token on this panel.** To try it,
replace `--spec 0` with `--spec 8 --drafter mtp` in the
[server command](docs/qwen4-amd-windows.md#chat-over-http). Both packs
include the drafter. Including prefill, output rates went from 95.27 to
125.49 tok/s for 2.25 and from 85.28 to 125.12 tok/s for 2.75.

The earlier reader selected DFlash2 with `--spec 8` alone. It changed
seven of eight greedy continuations before the prompt handling fix. See the
[per-run rates, token checks and replay commands](experiments/trellis_hip/QWEN_SPEC.md).

The [earlier D275 result](experiments/trellis_hip/QWEN_D275.md#development-measurements)
of 93.39 tokens/s (76.00 including prefill) used a different development
build with speculation off. The table uses a fresh baseline for each pack.

### Quality

The comparison below uses the same development inputs for all three models.
Lower perplexity and lower divergence from BF16 are better.

| Pack | Perplexity | KL from BF16 (nats) | MMLU subset |
| --- | ---: | ---: | ---: |
| H64 uniform | 4.99997 | 0.16817 | 369/456 |
| D275 mixed | 4.97541 | 0.10889 | 372/456 |
| Caldera STQ | 4.94361 | 0.07902 | 373/456 |

D275 narrowed the gap to STQ on 8,128 scored positions. One answer on a
reused subset cannot establish equal quality. These [development metrics](results/qwen4-caldera/d275.json)
do not evaluate the speculative outputs above.

The current build targets **one RX 9070 XT (gfx1201)**. The validated
starting point is 1,024 tokens of context and one active user. Other GPUs,
longer contexts and concurrent requests need their own checks.

## For developers

| Task | Start here |
| --- | --- |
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
