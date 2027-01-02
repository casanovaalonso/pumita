# Qwen4-HIP five-task greedy evaluation on Caldera

This page records the earlier spec 8 comparison. See the [later spec 4
replay](QWEN_MTP.md) for the serial state fix and optional MTP rebuild,
or the [server guide](../../docs/qwen4-mtp.md) to choose a drafter.

29 December 2026 · RX 9070 XT, 16 GiB · Windows 11 · HIP 7.2.1 · Qwen4-35B-A3B

| Pack | Plain | MTP, spec 8 | Gain, tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 106.39 | **124.07** | +17.68 | +16.6% |
| Pumita 2.75 | 107.71 | **136.28** | +28.57 | +26.5% |

MTP preserved every generated ID within each pack. We timed 589 tokens
per launch for 2.25 and 573 for 2.75. No output contained three
consecutive copies of any nonempty token sequence. On the earlier
[forced 512-token panel](QWEN_SPEC.md) long repetitions inflated the
apparent MTP advantage. Keep those numbers for fixed-length regression.

| Pack | Mode | Stream tok/s by launch | Median | Native | Visible incl. prefill |
| --- | --- | --- | ---: | ---: | ---: |
| 2.25 | Off | 106.46 / 106.21 / 106.39 | 106.39 | 107.13 | 77.78 |
| 2.25 | MTP | 123.96 / 124.07 / 124.09 | 124.07 | 124.57 | 86.18 |
| 2.75 | Off | 107.71 / 107.57 / 107.77 | 107.71 | 108.51 | 66.61 |
| 2.75 | MTP | 136.54 / 136.26 / 136.28 | 136.28 | 136.72 | 75.57 |

The last column counts visible tokens over total native prefill and
decode time. It excludes loading. See the [2.25](../../results/qwen4-caldera/live-uniform.json)
and [2.75](../../results/qwen4-caldera/live-d275.json) reports.
We retained an earlier complete series separately because another
application used the same GPU for 3D rendering during both packs.
No runs from that series enter the table. All output IDs also matched
that series.

### Where MTP helps

Median stream tok/s by task and accepted / offered proposals per run.

| Task | 2.25 off | 2.25 MTP | Accepted | 2.75 off | 2.75 MTP | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paris | 97.84 | 123.59 | 10/14 | 105.06 | 163.95 | 10/12 |
| Train | 105.30 | 115.94 | 50/118 | 109.03 | 135.06 | 42/89 |
| Python | 106.59 | 130.75 | 144/270 | 105.93 | 138.24 | 139/255 |
| Tokyo | 105.24 | 98.61 | 23/69 | 109.18 | 105.82 | 22/70 |
| Algebra | 107.31 | 126.22 | 116/240 | 109.81 | 140.59 | 114/229 |

2.25 accepted 343/711 (48.2%) and 2.75 accepted 327/655 (49.9%).
The larger pack emitted fewer IDs per verification window (2.26 vs
2.32 including stops), but each window cost less on average
(16.56 vs 18.61 ms, medians of total native decode time divided by
the window count). The packs also produced different answers on four
tasks. This comparison cannot isolate the effect of replacing some H64
projections with Q4.

## Reusing H64 weights across two tokens

With MTP enabled on both builds, the paired reader in Caldera `e30671867a`
decodes a weight once for two entries of the same expert. This is a
**separate** A B B A A B comparison against the same original binary.
The control was measured again to isolate the kernel change. Each
launch reproduced its pack's original greedy IDs and draft counters.

| Pack | Original MTP | Paired H64 MTP | Gain, tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 123.90 | **140.96** | +17.06 | +13.8% |
| Pumita 2.75 | 135.46 | **145.86** | +10.40 | +7.7% |

| Pack | Build | Stream tok/s by launch | Median | Native | Visible incl. prefill |
| --- | --- | --- | ---: | ---: | ---: |
| 2.25 | Control | 123.87 / 123.90 / 123.96 | 123.90 | 124.40 | 86.07 |
| 2.25 | Pair | 140.91 / 140.96 / 141.12 | 140.96 | 141.32 | 95.76 |
| 2.75 | Control | 135.17 / 135.46 / 136.23 | 135.46 | 135.87 | 75.06 |
| 2.75 | Pair | 145.82 / 145.86 / 147.15 | 145.86 | 146.18 | 79.10 |

See the per-process [uniform](../../results/qwen4-caldera/live-reuse-uniform.json)
and [mixed](../../results/qwen4-caldera/live-reuse-d275.json) results.
D275 uses Q4 for some projections. Only H64 projections share weights.
Within these two builds the microbenchmark and end-to-end evaluation
both favor pairing. The sample covers five prompts and one device.

## What the rates measure

The [upstream evaluation](https://github.com/hibobmaster/9070XT-Qwen4-35B-A3B-EXL3/blob/f8f0ee4/src/server/qwen4_server.cpp)
runs QA, train speed, Python, an XML tool call and algebra, in that order.
Each launch starts a fresh engine. There is no warm-up request. We ran
A B B A A B on each pack with A plain and B MTP, one request at a time.
Greedy generation has no presence or frequency penalty and a repeat
penalty of 1. Each prompt starts from scratch. Stop IDs are 248044 and
248046. Both packs stopped naturally except for Python, which exhausted
its budget after the function and tests, partway through the explanation.

| Task | Effort | Input | Limit | Visible 2.25 | Visible 2.75 |
| --- | --- | ---: | ---: | ---: | ---: |
| Paris | off | 43 | 128 | 14 | 15 |
| Train | off | 66 | 192 | 93 | 76 |
| Python | off | 58 | 256 | 256 | 256 |
| Tokyo | off | 177 | 128 | 39 | 39 |
| Algebra | low | 43 | 256 | 192 | 192 |

Each rate is a ratio of sums over all five requests. Reported rates
are medians over three launches per mode. The stream rate counts
non-stop output tokens after the first token of each response, divided
by elapsed seconds from receipt of the first token to receipt of
`DONE`. This includes the cost of stopping. Reading Caldera's pipe
introduces a timing difference versus Qwen4-HIP's internal clock.
Caldera can flush several tokens together. The reports also give
`native_tps`, all emitted IDs including the first token and stop ID
divided by Caldera's own decode time. Neither includes prompt processing.

[Qwen4-HIP's published greedy runs](https://github.com/hibobmaster/9070XT-Qwen4-35B-A3B-EXL3/blob/6138912702302649bf4f3b038e33c71f76533e43/benchmarks/data/live-decode.csv)
report **346.6 tok/s** for EXL3 v3, 617 visible tokens, 612 timed,
435/530 proposals accepted. This is an external reference. We did not
run that model here. Output sequences, speculation policy, runtime,
timing boundaries and memory strategy differ. The upstream command
reserves 327,680 context positions. Caldera reserves 1,024 with FP16 KV,
direct PLE, 256-token prefill chunks and all 10,240 experts resident.
These five inputs do not measure performance at long context.

## Fixture and reproduction

[Fixture](qwen4_live_ids.txt) derived from the upstream evaluation at
`f8f0ee4` under [Apache 2.0](qwen4_live_ids.LICENSE). We applied
`format_qwen4_chat` to the five built-in cases, including the tool
schema, then stored the generation limit followed by the decimal IDs
from `BpeTokenizer::encode` on each line. We used the
[EXL3 v3 tokenizer](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB/blob/197e5d7b1bab34a7eccf071c507049b6544d4e54/tokenizer.json).
Both packs independently encoded the formatted text to the same IDs and
decoded them back to the same text. The upstream table calls algebra
47 tokens. Its source and this tokenizer produced 43, so we kept the
source input without padding.

Follow the [Windows build and verification guide](../../docs/qwen4-amd-windows.md)
through GPU selection. Use the same [Caldera source](https://github.com/casanovaalonso/caldera/tree/bcdb7e5738b0299bc16c24559c1f6b7faef3b4db)
as the [fixed-length panel](QWEN_SPEC.md). Select `uniform` or `d275`
and its matching model. Stop other GPU jobs and use a new directory.

```powershell
$env:HIP_VISIBLE_DEVICES = $physical
& $python -EBs experiments/trellis_hip/qwen4_live.py --pack $pack --model $model --engine $engine --engine-sha256 $engineHash --out "build/live-$pack-01"
if ($LASTEXITCODE) { throw 'Inspect the run logs and token checks' }
```

The [runner](qwen4_live.py) checks the engine, runtime, profile, model,
placement and protocol, then saves stdout, stderr, per-task timings,
speculation counters and SHA-256 of all output IDs as little-endian
int32. A disagreement within a pack fails the comparison after saving
the results. With `--candidate PATH --candidate-sha256 HASH`, A and B
both use MTP and B uses the candidate executable. Each executable needs
its own matching HIP runtime and relative profile path.
