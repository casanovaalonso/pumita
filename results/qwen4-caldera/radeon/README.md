# Qwen4-35B-A3B on a Radeon RX 9070 XT

These CSVs summarize the [Radeon comparison](../../../docs/qwen4-radeon.md) on Windows 11 with 16 GiB of VRAM and 32 GiB of system RAM. Service, context, order and quality use selected runs from an 88-process campaign. All engines received identical token IDs per task with greedy decoding, no speculation, no prompt reuse and one excluded warm-up batch. Times are client observations in seconds. Blank cells indicate unavailable or inapplicable measurements.

| Configuration | Engine and weights |
|---|---|
| `caldera-stq3`, `fork-stq3` | Caldera upstream `52b2536` and fork `34b974a` with the same STQ 3.000 pack |
| `fork-h64-2.25`, `fork-h64-2.75` | Caldera fork with Pumita H64 at the indicated expert bits per weight |
| `llama.cpp-iq3`, `tintero-iq3` | llama.cpp b13865 and Tintero 0.4.1 with the same IQ3_XXS and Q8_0 GGUF shards |
| `radiance-mx2.8` | Brilliance Server with Radiance 2.14.0 and MX2.8 |

KV was FP16 except for Radiance BF16. Tintero disabled load-time requantization and capped the expert cache at 9,500 MiB. llama.cpp used hipBLASLt, 512-token microbatches and an 8 GiB working-set limit. Radiance used a disk tier and a 384 MiB host pool, reduced to 288 MiB for long context. Cross-format results compare complete configurations.

## Reading the tables

* [Service](service.csv) uses four HumanEval tasks (129, 81, 124, 156) rotated across three rounds, up to 112 output tokens each and 4,608 positions per client. Divide non-EOS output tokens by summed batch completion times for `output_tok_s`. For `first32_tok_s`, divide 384 by the sum of each batch's latest token-32 arrival. TTFT and TT32 start at batch release. Nearest-rank p95 is the maximum of 12 observations. Streaming rate divides post-first tokens by summed first-to-last intervals. Overlap counts batches with all streams active together.
* VRAM covers the board including the desktop. Peak minus prelaunch baseline gives the delta. RSS and private commitment cover the engine process. Sampling can miss peaks. Expert slots report initial GPU capacity out of 10,240.
* [Context](context.csv) measures exact eight-digit retrieval at 10%, 50% and 90% depth. Input rate divides prompt length by median TTFT. Memory covers the whole run at each context capacity. The 131,072-token tests used separate processes.
* [Order](order.csv) alternates submission order within one process per configuration. Each order has three pairs of 466 and 8,192 input tokens. Timings are medians, including each short response's longest inter-token gap.
* [Quality](quality.csv) scores one freely generated A–D token on MMLU and ARC-Challenge. Invalid answers count as misses. Removing one development duplicate left 711 questions. The separate 1,424-question replication also excludes repeated stems. [Paired differences](paired.csv) use B minus A in percentage points. Draw 50,000 multinomial samples of size `n` with NumPy `default_rng(9070)` per pair using observed proportions for B-only, A-only and tied outcomes in that order. The exploratory equivalence flag requires the entire percentile 95% interval inside ±3 points.
* [Prefill](prefill.csv) summarizes earlier single-client benchmarks with 17,408 context positions, FP16 KV and 10,240 expert slots. Each fixed block reports medians over three starts. Automatic selection used one start per mode. The baseline uses the older reader. Engine rates use the prefill timer. Wall rates include first-token delivery. Fixture names represent nominal lengths.
* [Energy](energy.csv) uses a separate Caldera development build (AU2) with 10,240 expert slots. ADL sensor 73 estimates board energy by trapezoidal integration. Divide joules by 40,960 input positions for ten prefill requests or 2,016 emitted tokens for 18 generation requests including prefill. Shift bounds move the sampling window by up to 120 ms. DFlash2 and embedded MTP used 8- and 4-token windows. Acceptance divides accepted drafts by offers. Verification time is per emitted token.

Rounded aggregates support arithmetic checks. Exact replay requires the original inputs, builds and timing records.
