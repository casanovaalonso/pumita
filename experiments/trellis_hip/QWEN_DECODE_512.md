# Qwen4-35B-A3B decode on RX 9070 XT, 24 December 2026

These HIP 6.4 runs use four fixed prefixes and a 512-token generation
limit. For prompt processing and generation on the newer Caldera reader,
see the [Radeon benchmarks](../../docs/qwen4-radeon.md).

**Uniform H64 generated 92.58 tokens/s versus 75.27 for STQ (+23.0%).**
STQ processed the input faster at 109.56 versus 101.41 tokens/s.
The routed expert stage explains most of the variation across prompts. A layout
control reproduced the effect with the same weights and exactly the same generated
IDs within each model. These are four development prompts on one Windows machine.
They do not measure model quality or isolate the cost of the two codecs on identical routes.

The [development panel](QWEN_MIXED.md) also reports accuracy and two
earlier 64-token speed probes. The final short probe gave nearly identical
speeds. The longer runs below used the same prefixes and excluded the mixed
H64 + Q4_K pack.

## Uninstrumented comparison

Each leg started a new Caldera process with a 128-token warm-up prompt and
64 generated tokens, excluded below. Each measured request used the first
128 tokens from one of rows 0 to 3 of the pinned evaluation file, in order.
Row 4 supplied the warm-up. All responses reached 512 greedy tokens. The stop
ID was set to 248319 to minimize early stops. Context was 1024, prompt reuse
and speculation were disabled and PLE used direct SSD reads. Each model
generated 4096 measured tokens. The first 64 tokens of each sequence also
matched the earlier 712-question checkpoint probe for that model.

| Leg | Model | Decode tokens/s |
|---|---|---:|
| A1 | STQ | 75.57 |
| B1 | H64 | 92.50 |
| B2 | H64 | 92.66 |
| A2 | STQ | 74.96 |

| Decode tokens/s | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 | Pooled | ms/token |
|---|---:|---:|---:|---:|---:|---:|
| STQ | 94.11 | 83.02 | 54.79 | 81.82 | 75.27 | 13.286 |
| H64 | 96.64 | 95.50 | 82.15 | 97.92 | 92.58 | 10.801 |

Throughput divides total tokens by summed engine decode time. Prompt 3
accounts for 61.1% of the total time saved. Prefill alone favored STQ
(109.56 vs 101.41 tokens/s on these short prompts). Pack sizes were
28,514,016,766 and 25,322,475,195 bytes respectively. Each token routes to
8 of 256 experts per layer. The full file size is a poor proxy for traffic per token.

## Timing instrumentation

With both `--profile` and `--decode-timing` the original binary ran at
63.68 tokens/s for STQ and 76.19 for H64. Timing added 2.42 and 2.32 ms/token
respectively. Both ran one token per window with zero adaptive swap bytes.
Commit and emit took 0.01 to 0.02 ms/window. Most time was inside `verify`.

The single-request path collects stage stamps but only the batch loop prints
`profile_report()`. A separate diagnostic executable links an instrumented
copy of `decode/verify/execution.cpp` against the local Caldera build.
It emits that report every 64 windows and clocks the HIP host path around
PLE prefetch, gather and graph launch. Each value below averages eight blocks
per prompt, after discarding the warm-up block. `VRAM hits` covers the grouped
routed expert call between stamps 19 and 20 in `record_moe.cpp`. GDN and QSA
contributions are summed. It does not measure physical VRAM hit rate.
Host launch overlaps GPU work. Stage times must not be added to host totals
or subtracted from the uninstrumented benchmark.

## Placement control

I reversed the 10,240 ranked (layer, expert) pairs in a separate file and
restored the original order in a third process per pack. All six diagnostic
legs produced exactly the benchmark IDs for their respective models.
The table reports **routed expert milliseconds per token**.

| Pack and order | Prompt 1 | Prompt 2 | Prompt 3 | Prompt 4 | Mean |
|---|---:|---:|---:|---:|---:|
| STQ original | 3.204 | 4.640 | 10.329 | 4.114 | 5.572 |
| STQ reversed | 7.359 | 6.788 | 3.299 | 7.104 | 6.137 |
| STQ restored | 3.285 | 4.605 | 10.285 | 4.188 | 5.591 |
| H64 original | 3.038 | 3.333 | 4.826 | 2.993 | 3.547 |
| H64 reversed | 3.976 | 4.140 | 3.243 | 3.895 | 3.813 |
| H64 restored | 4.016 | 3.346 | 4.844 | 3.004 | 3.803 |

Prompt 3 changed from slowest to fastest and back for both models.
The first H64 prompt also showed run-to-run variation at the original
placement, so the control is strongest on prompt 3. Reversal made the
average expert stage slower. The probe also showed variability in other
stages between processes. For example, STQ total GPU time averaged 13.07
and 14.87 ms at the original placement despite similar expert timings.

| Restored placement, ms/token | STQ | H64 |
|---|---:|---:|
| GPU stages combined | 14.871 | 12.660 |
| Routed experts | 5.591 | 3.803 |
| Other GPU stages combined | 9.280 | 8.857 |
| Vocabulary head, included in other stages | 1.050 | 1.026 |
| PLE submit + gather on host | 0.134 | 0.119 |

The remaining GPU stages dominate H64 in aggregate. The routed stage
accounts for about 81% of the GPU time difference in the restored pair.
The original STQ probe had 72.16 tokens/s versus 63.74 on restoration,
so the main throughput claim uses only the uninstrumented ABBA run.

Caldera placed all 10,240 experts in its device cache (11.39 GiB STQ,
8.44 GiB H64). Windows GPU process counters during the controls showed
about 10.93 GiB dedicated and 7.45 GiB shared for STQ, 10.89 GiB dedicated
and 4.12 GiB shared for H64 at steady state. Shared usage includes mapped
host buffers. The counters cannot assign specific experts to physical pages.
Memory pressure is a credible explanation for placement sensitivity.
Confirming it requires a repeat with more dedicated memory available and
a trace of GPU memory residency and PCIe transfers. Nothing here establishes
a hardware limit or a universal 23% kernel speedup.

## Checking the results

The [measurement file](../../results/qwen4-caldera/decode-512.json) contains
the four uninstrumented runs in execution order, followed by two separate
profiled runs. Each timing array follows prompt order. Output hashes cover
512 signed little-endian 32-bit token IDs per continuation. The diagnostic
arrays report milliseconds per token. The host clock for graph launch
overlaps the GPU clock.

To check the headline numbers from the repository root with Python 3, run

```python
import json
from pathlib import Path

data = json.loads(Path("results/qwen4-caldera/decode-512.json").read_text())
for model in ("stq", "h64"):
    runs = [r for r in data["runs"] if r["model"] == model]
    count = len(runs) * len(data["prompt_rows"])
    decode = sum(sum(r["decode_ms"]) for r in runs)
    prefill = sum(sum(r["prefill_ms"]) for r in runs)
    print(model, "decode", round(count * 512000 / decode, 2),
          "prefill", round(count * 128000 / prefill, 2))
```

## Reproduction and limits

The [Caldera revision](https://github.com/casanovaalonso/caldera/tree/e1006451ddb354cc41343a1db717cb2c56a36f1b)
used HIP 6.4. The reader's local executable name was `basalt-mixed.exe`.
Both packs used the same binary. The measurement file identifies the
executable, the two packs and the evaluation corpus by SHA-256.

The calculation above reproduces the reported rates without GPU access.
Repeating the inference experiment requires the original tokenized inputs,
pack files, reader and hardware. The stage breakdown additionally requires
the local diagnostic build. These artifacts are outside this report.
