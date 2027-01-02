# Qwen4 on the RX 9070 XT

[Get the model](qwen4-mtp.md) · [Earlier quality and timing studies](qwen4-results.md) · [Download the measurements](../results/qwen4-caldera/radeon/)

**Choose 2.25 for speed and memory headroom.** On this PC, waiting for the
first token after a 65,536-token prompt took 11.10 seconds with 2.25 and
18.47 seconds with 2.75. **Choose 2.75 for higher fidelity to BF16.** It
reduced mean KL divergence by 35.25% and used 1.87 GiB more expert memory.
The difference of two solved HumanEval tasks is inconclusive.

These are measurements from **one Windows 11 PC**, one RX 9070 XT (gfx1201,
16 GiB VRAM), 32 GiB system RAM and SSD storage. The cross-engine tests used the
[Caldera reader at 34b974a](https://github.com/casanovaalonso/caldera/tree/34b974aca9b96f469eff3a380ab0b5b67aff9e55),
HIP 7.2.1, both packed prefill build options and the complete Pumita
`mtp/` files. The expert weights fit on the card at short context. The
10.73 GiB per-layer embedding table stays on SSD with `--ple-io direct`.
The GPU also needs room for the rest of the model, context, working
buffers and any speculative decoder. The decoder, energy and prefill
experiments below used separate development builds.

## How fast will a reply feel?

For one person writing code, start with **DFlash2**. The first column of
rates below counts tokens emitted per second over the entire timed request
sequence, including prompt processing. The decode column uses the engine's
generation timer. Both exclude model startup.

| Pack | Decoder | End to end, tok/s | Decode, tok/s | Draft accepted | Tokens per window | Board W | J per output token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.25 | Direct | 98.01 | 115.58 | — | 1.00 | 224 | 2.29 |
| 2.25 | MTP | 159.66 | 215.75 | 88.79% | 3.35 | 257 | 1.61 |
| 2.25 | DFlash2 | **185.20** | **261.15** | 81.84% | 5.62 | 272 | **1.47** |
| 2.75 | Direct | 72.26 | 83.45 | — | 1.00 | 195 | 2.70 |
| 2.75 | MTP | 117.07 | 151.60 | 85.91% | 3.29 | 219 | 1.87 |
| 2.75 | DFlash2 | **128.94** | **171.48** | 82.80% | 5.45 | 227 | **1.76** |

We timed six HumanEval prompts (129, 81, 124, 156, 93 and 140) three
times each, with 112 output tokens per request. Each row covers 2,016
generated tokens in a warmed process. The prompts span 167–466 tokens.
For this panel we used the local AU2 build with automatic prefill and
decode timing enabled. Its SHA-256 was
`e521807d5547ac7b498fd31df0b59d8afc5c482fa04d6b329b9be968ca31371f`.
The block limit was 4,096 except for 2.75 with DFlash2, which used 3,584.
We used one client, 4,608 context positions, greedy generation, FP16 KV,
no prompt cache and no suffix draft. DFlash2 used width 8. MTP used
the embedded draft at width 4, without the separate calibrated bank.
All 18 output sequences matched direct generation within each pack.
These truncated outputs measure speed. The [functional tests](qwen4-results.md#quality)
use complete answers.

DFlash2 gets more tokens through each verification window even when a
smaller fraction of its proposals is accepted. For 2.25, verification
took 8.61 ms per emitted token with direct generation, 4.09 ms with MTP
and 3.50 ms with DFlash2. For 2.75 the values were 11.94, 6.04 and
5.28 ms. We integrated sampled ADL board power over the timed interval
and divided by tokens delivered. This estimate excludes the rest of the
PC. The [energy measurements](../results/qwen4-caldera/radeon/energy.csv)
cover a single process per mode. The [earlier five-task test](qwen4-results.md#decoding)
used natural stopping and calibrated MTP, so its rates differ.

## Long prompts

Median seconds from submission to the first token, including prefill.
The engine was already loaded. Each cell covers three different searches
for an eight-digit constant placed near 10%, 50% or 90% of a C++ project
snapshot with eight decoys. Both packs answered all three correctly at
each length. This checks retrieval of a specific value. It says little
about editing or reasoning across a whole codebase.

| Input tokens | 2.25 | 2.75 |
| ---: | ---: | ---: |
| 4,096 | 0.72 s | 1.19 s |
| 16,384 | 2.64 s | 4.41 s |
| 32,768 | 5.31 s | 8.94 s |
| 65,536 | **11.10 s** | **18.47 s** |
| 131,072 | 25.86 s | 131.61 s |

Through 65,536 tokens, both packs used one client, 66,560 context positions,
direct generation, FP16 KV, no prefix reuse, up to 16 output tokens and
10,240 expert slots. Before launch the desktop used 1,700 MiB for the
2.25 run and 1,792 MiB for the 2.75 run. Automatic prefill chose blocks
of 4,096 and 1,024 respectively. The 131,072-token row comes from a
separate test with 132,096 positions. The 2.25 run kept all 10,240
expert slots. The 2.75 run had 9,465 and borrowed cache space for
prompt processing. An allocated slot alone cannot guarantee physical
residency under Windows. [Context measurements](../results/qwen4-caldera/radeon/context.csv)

To try a comparable memory budget, use the [manual launch](qwen4-mtp.md#verify-and-start-chat)
with `$context = 66560` and `$mode = 'plain'`. Keep FP16 KV, direct
PLE reads, automatic prefill and one user. The measured runs submitted
token IDs directly to the engine. A chat template adds tokens and HTTP
adds delivery overhead.

### Choosing a prefill block

Follow the [build and launch guide](qwen4-amd-windows.md#automatic-prefill).
Enable both `--exact-prefill` and `--d275-prefill` in the build helper.
With one GPU and one client, leave `--prefill` unset or use `--prefill auto`.
The reader estimates space for experts, the decoder and pending buffers
before choosing the largest block that fits, in steps of 256 up to 4,096.
Check the startup log. If a separate workspace will not fit, the engine
can borrow expert cache space. A fixed block remains useful for reproducing
an older result.

| Pack | 4K input, old 256 | Packed 1024 | Packed 4096 | 16K input, old 256 | Packed 1024 | Packed 4096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.25 | 945 | 3,946 | 4,823 | 947 | 4,256 | 6,046 |
| 2.75 | 924 | 3,588 | 4,616 | 935 | 3,965 | 5,903 |

These are engine prefill tokens/s, medians of three independent starts
per cell without speculation. The change combines a new packed expert
path and larger blocks. At 16K the ratios are 6.39× and 6.31×. These
rates exclude generation and differ from the first-token timings above.
The [prefill measurements](../results/qwen4-caldera/radeon/prefill.csv)
give the actual input counts and separate engine and client rates.
Across the three starts with 4,096-token blocks, the 16K rates ranged
from 5,986 to 6,066 on 2.25 and 5,893 to 5,941 on 2.75.

A separate `basalt-bench` pass on AU2 used 17,408 context positions, seed 725,
FP16 KV and automatic expert placement. The 4K and 16K fixtures contained
4,191 and 16,676 actual prompt tokens. No tokens were reused. Each row
below is one run with all 10,240 expert slots available.

| Pack | Decoder | Automatic block | 4K prefill, tok/s | 16K prefill, tok/s |
| --- | --- | ---: | ---: | ---: |
| 2.25 | Direct | 4,096 | 4,709 | 6,062 |
| 2.25 | DFlash2 | 4,096 | 4,779 | 5,973 |
| 2.25 | Embedded MTP | 4,096 | 4,736 | 5,882 |
| 2.75 | Direct | 4,096 | 4,652 | 5,928 |
| 2.75 | DFlash2 | 1,792 | 3,619 | 4,566 |
| 2.75 | Embedded MTP | 2,560 | 4,081 | 5,142 |

The [packed reader](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/model-file/trellis-h64-prefill.md)
keeps the reduction order of 256-token windows. The packed-path check
matched 148 full-vocabulary distributions bit for bit. The automatic
selector matched 157 more comparisons against 256-token controls, with
248,320 FP32 log probabilities per sampled position. The selector checks
also covered 1,201 simulated budgets and 28 generation requests including
warmups with DFlash2 or MTP. The complete [HumanEval runs](qwen4-results.md#prefill)
tested earlier reader changes. They were not repeated for the selector.

## Serving one or more users

The following comparison ran locally on the same PC. We sent identical
token IDs to every configuration, checked hashes and excluded prompt reuse.
Generation was greedy, with speculation disabled. Each service row uses
12 requests, four HumanEval prompts in three rotated rounds, at most
112 output tokens per request and 4,608 context positions per user.
One warmup batch per process was excluded. The 65,536-token column comes
from the separate retrieval experiment.

| Engine and weights | 1 client, tok/s | 2 clients, tok/s | 4 clients, tok/s | 65,536 input, first token |
| --- | ---: | ---: | ---: | ---: |
| Caldera upstream · STQ3 | 31.55 | 35.64 | 38.03 | 105.55 s |
| Caldera fork · STQ3 | 30.49 | 32.96 | 35.23 | 108.10 s |
| Caldera fork · Pumita 2.25 | 101.69 | **144.26** | **194.88** | **11.10 s** |
| Caldera fork · Pumita 2.75 | 83.87 | 84.29 | 124.41 | 18.47 s |
| llama.cpp · IQ3_XXS | 49.98 | 64.15 | 77.84 | 59.66 s |
| Tintero · IQ3_XXS | **110.28** | 107.45 | 151.23 | 27.82 s |
| Radiance via Brilliance · MX2.8 | 39.40 | 20.64 | 18.84 | 69.48 s |

**Rates are aggregate.** Divide all output tokens, excluding stop tokens,
by the sum of each batch's time until its last client finishes. This
includes prefill, queueing and delivery. A group rate of 194.88 tok/s
does not mean each of four users sees 194.88 tok/s. Caldera and Tintero
used native streams. The other two used local streaming HTTP. Some
Brilliance answers ended early. The [service data](../results/qwen4-caldera/radeon/service.csv)
also report a common first-32-token horizon and memory peaks.

For one client the three rounds ranged from 99.80 to 102.72 tok/s on
2.25, 82.02 to 84.84 on 2.75 and 106.07 to 112.79 on Tintero.
The median first-token waits were 209, 236 and 135 ms respectively.
At four clients the corresponding waits were 792, 1,637 and 356 ms.
This is why the fastest aggregate rate may still feel slower to one user.

**Same-file controls.** [Upstream](https://github.com/yassinsolim/caldera/tree/52b25363ffd8f8c4392f106502c46308f744c9ed)
and the fork used identical [STQ3 weights](https://huggingface.co/yassinsolim/Qwen4-35B-A3B-Caldera/tree/de932e8ec844d1f9bafbe58a927ca2dcc5096db8),
expert profile and slot counts. The fork trailed upstream by 3.3–7.5%
on that service workload. [Tintero](https://github.com/GodGMN/tintero/tree/ad67b4dd1215a3ff3cb1c7eba1c5527482614cf1)
and [llama.cpp b13865](https://github.com/ggml-org/llama.cpp/releases/tag/b13865)
shared the same [IQ3_XXS and Q8 n-gram files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5b8788d17dd22efd7ba0b78c05ac2d02ce35a121).
Comparing Pumita against those systems changes both engine and weights.
The Pumita advantage at longer contexts or higher concurrency cannot
be assigned to the fork alone.

<details>
<summary>Memory, launch settings and limits of the comparison</summary>

- The desktop occupied 1,641–1,772 MiB of VRAM before the final service
  runs and 1,628–1,792 MiB before the main long-context runs. The same
  physical limits allowed different GPU, host and disk placements.
  File caches were not flushed and clocks were not locked. The timings
  describe a single machine. Repeated prompts are not independent samples
  of new tasks.
- Caldera used direct PLE reads and `qwen4exp-40x256.prof`. The service
  test requested a fixed 4,096-token block. The long Pumita tests used
  automatic sizing. Long STQ3 runs used 9,813 expert slots in each build.
- Tintero disabled extra dense requantization, retained BF16 KV projections
  and used 9,500 MiB for the expert cache and 4,096 MiB for its host pool.
  Its 4,096-token window uses subblocks up to 2,048 on this device.
- llama.cpp used ROCm 10, a 4,096 logical batch, a 512 microbatch and an
  8 GiB Windows process working-set limit. Its fit margin was 800 MiB
  for service and 2,480 MiB for the long run. All reported measurements
  use the corrected gfx1201 hipBLASLt library path.
- [Brilliance for Windows](https://github.com/adamczhang/Brilliance/tree/4ff1e0e5f31d15ff5a05812df2ed63c1d53d466f)
  used Radiance 2.14.0 with [MX2.8](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-MX2.8-DFlash2/tree/441a5c014dbe3f7cd610036dca6e08ba89a22d46),
  BF16 KV (the others used FP16), a 15 GiB GPU budget and disk-backed
  weights. The host pool request was 384 MiB for service and 288 MiB
  for the long run. We did not run native Linux Radiance.
- An earlier scoring run on the fork with STQ3 showed a sharp slowdown
  alongside a jump in Windows page faults. The service table uses fresh,
  separate service processes. The evidence does not establish a hardware
  limit or isolate the cause of the slowdown.

</details>

### When a short request arrives with a long one

An 8,192-token lookup and a 466-token code request shared a process.
We submitted the pair in each order at three lookup positions, with
no prefix reuse. The table shows median seconds for the short request.

| Pack | First token, short first | First token, short second | Token 32, short first | Token 32, short second |
| --- | ---: | ---: | ---: | ---: |
| 2.25 | 0.25 | 7.24 | 7.21 | 7.51 |
| 2.75 | 0.54 | 2.88 | 3.31 | 3.33 |
| Tintero IQ3 | 0.23 | 0.22 | 3.53 | 3.54 |

With 2.25 the first token could arrive quickly and then the stream
paused for almost seven seconds. For this mix, 2.75 delivered the first
32 tokens sooner despite its lower aggregate throughput on short prompts.
[Order and pause measurements](../results/qwen4-caldera/radeon/order.csv)

## How close was answer quality?

We let each model generate one token freely after `Answer:` and scored
a single correct A–D letter after trimming whitespace. Invalid formats
score zero. The [development MMLU test](qwen4-results.md#quality) instead
compares option scores. These panels do not give official benchmark scores.

| Engine and weights | Common panel | Separate follow-up |
| --- | ---: | ---: |
| Caldera upstream · STQ3 | 590/711 (82.98%) | — |
| Caldera fork · STQ3 | 587/711 (82.56%) | — |
| Caldera fork · Pumita 2.25 | 598/711 (84.11%) | 1,216/1,424 (85.39%) |
| Caldera fork · Pumita 2.75 | 597/711 (83.97%) | 1,219/1,424 (85.60%) |
| llama.cpp · IQ3 | 605/711 (85.09%) | 1,230/1,424 (86.38%) |
| Tintero · IQ3 | 606/711 (85.23%) | 1,224/1,424 (85.96%) |
| Brilliance · MX2.8 | 598/711 (84.11%) | — |

The first panel used 455 MMLU items across 57 subjects and 256
ARC-Challenge items. One of the initial 712 prompts duplicated a
development token sequence and was removed for all engines. Filtering
also on question wording leaves 710 items. The first panel could not
establish equivalence between either Pumita pack and either IQ3 engine
under the chosen margin.

We therefore fixed a new set of 912 MMLU and 512 ARC-Challenge items
before running those four configurations again. We excluded IDs, token
sequences and normalized question stems seen in development or the first
panel and deduplicated the new set. All six paired 95% intervals lay
within the exploratory ±3 percentage point margin in this follow-up.
For example, Tintero minus 2.25 was +0.56 points, with an interval of
−0.91 to +2.04. We used 50,000 paired bootstrap draws, seed 9070, with
no multiple-comparison adjustment. Results apply to these tasks and
this scoring rule. They do not prove equal coding, reasoning or chat
quality. A dash means the configuration was not included in the follow-up.

[Panel breakdown](../results/qwen4-caldera/radeon/quality.csv) · [Paired intervals](../results/qwen4-caldera/radeon/paired.csv)

## Hardware and weight checks

The 4,096-token direct prefill profile attributed about 50–52% of time to
expert projections. A separate streaming read calibration reached
610.81 GB/s. In six isolated layer-13 projection captures, active occupancy
ranged from 39.2% to 58.7% and L2 misses from 1.8% to 6.0%. The local
matrix-instruction issue estimate ranged from 16.6% to 46.6% on the
sampled SIMD. Profiling added 22–37% to those runs. The
[hardware appendix](qwen4-radeon-hardware.md) gives the per-kernel
measurements, register counts, roofline assumptions and synchronization
gaps. These samples cannot establish a whole-model speed ceiling.

The H64 audit checked 20,480 main-model and 512 calibrated draft
factorizations. All passed. In the first rebuild of 2.25, 30,719 of
30,720 expert matrices matched byte for byte. One scale differed by a
byte. Three repeats and an independent CPU calculation supported the
published value. The original variation remains unexplained. All 23,040
H64 matrices in 2.75 matched their 2.25 counterparts and 7,680 Q4
matrices matched the CPU reference. These results concern the published
H64 and D275 packs. Experimental U2 weights are outside this comparison.
