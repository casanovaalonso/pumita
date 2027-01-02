# Pumita 2.75 on one RX 9070 XT

[Build](qwen4-amd-windows.md#prepare-the-build) · [Launch](#launch) · [Short prompts](#short-prompts) · [Long prompts](#long-prompts) · [Current Radeon measurements](qwen4-radeon.md) · [Historical quality results](qwen4-results.md#quality)

For routine chat, start with the [manual server](qwen4-mtp.md#verify-and-start-chat),
set `$version = '2.75'` during download and use `--prefill auto`. Try
**DFlash2 for code** and **plain generation** for brief replies. To
use a calibrated MTP bank, select `$mode = 'cal'` in that guide.

For optional memory supervision or the **64k** conversation profile, use
the [launcher below](#launch). These four profiles belong to
[`serve_d275.py`](../experiments/trellis_hip/serve_d275.py).

| Profile | Window | Generation | Additional file |
| --- | ---: | --- | --- |
| `dflash2` (default) | 1,024 | DFlash2, width 8 | None |
| `plain` | 1,024 | Direct | None |
| `mtp` | 1,024 | Calibrated MTP, width 4 | `cal.bin` beside the model |
| `64k` (preview) | 70,144 | Direct, one live prefix | None |

All four use the rebuilt **2.75** pack from `mtp/`, mapped host experts,
FP16 KV and direct PLE reads. The supervisor passes `--prefill 256` for
all four profiles and has no block-size option. Mapping avoids an
additional resident copy of the experts in host RAM. Only `64k` explicitly
requests all 10,240 expert slots. Check the actual count in the engine
log. Even a full cache cannot guarantee physical residency under Windows.

## Automatic prefill on 2.75

With the [packed reader in Caldera 34b974a](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/model-file/trellis-h64-prefill.md#automatic-block-size),
the manual server can choose a block up to 4,096 tokens for a single
user on one GPU. It accounts for free VRAM, context, the expert cache and
the active decoder at startup. Look for `H64 prefill auto` and
`prompt chunk auto` in the engine log.

In a native `basalt-bench` check with automatic expert caching, one run
per mode at context 17,408 on a 16 GiB RX 9070 XT selected these blocks.
The [Radeon comparison](qwen4-radeon.md) also covers longer contexts.

| Decoder | Block in tokens | Reserved workspace in MiB |
| --- | ---: | ---: |
| Plain | 4,096 | 1,356 |
| DFlash2, width 8 | 1,792 | 703 |
| Embedded MTP, width 4 | 2,560 | 1,040 |

These are observed choices. A different context or another GPU workload
can change them. A manual `--prefill 4096` can leave too little room for
the dedicated workspace with DFlash2.

## Launch

1. Use the [Windows build](qwen4-amd-windows.md#prepare-the-build) with
   `$d275Prefill = $true` and the standard CPU path. The recipe also
   enables `$exactPrefill` for uniform 2.25. The supervisor checks the
   build records and rejects the experimental `--cpu-avx2` build.
2. [Download the rebuilt model](qwen4-mtp.md#download-one-pair) with
   `$version = '2.75'`. Only `mtp` needs `$includeBank = $true`.
   Keep the same PowerShell open at the Pumita root. For a restart use
   [the environment block](qwen4-mtp.md#restart-without-downloading-again).
3. Close other model servers. Use CPython 3.12 x64 on Windows 11 with one
   discrete RX 9070 XT. Install the server requirements once and identify
   the RX 9070 XT ordinal with HIP visibility filters cleared.

```powershell
& $python -m pip install -r "$c/requirements.txt"
if ($LASTEXITCODE) { throw 'Server dependency installation failed' }
Remove-Item Env:HIP_VISIBLE_DEVICES,Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL -ErrorAction SilentlyContinue
& "$env:HIP_PATH/bin/hipInfo.exe"
if ($LASTEXITCODE) { throw 'HIP device query failed' }
```

Set the physical device number and choose one profile. The defaults for
the checkouts and build directory match the build guide. For another
location, supply `--caldera`, `--build` or `--model`. The model path must
point to the same bytes. Each launch reads the full file to verify it.

```powershell
$physical = 0  # Replace with the RX 9070 XT ordinal
$preset = 'dflash2'  # Or 'plain', 'mtp' or '64k'
& $python -EBs experiments/trellis_hip/serve_d275.py --gpu $physical --profile $preset
```

Open [local chat](http://127.0.0.1:8080/) when ready. The API listens
on `127.0.0.1:8080/v1` with model ID `qwen4`. Use `--port` to change
ports. Stop with Ctrl+C. Append `--check-only` to check files, port,
telemetry and available memory without launching the server. It cannot
establish that a future allocation will fit. For the `mtp` profile, place
the verified `cal.bin` beside the model, including when using `--model`.

**Validation boundary.** The historical measurements below used the
native engine and an earlier local server setup. The portable [launcher](../experiments/trellis_hip/serve_d275.py)
and [Windows supervisor](../experiments/trellis_hip/qwen_radeon_guard.py)
are an opt-in preview. A fresh installation and an end-to-end run of this
packaging are still pending. The launcher checks the engine and HIP libraries
against the local build records, plus pinned hashes for the model, profile
and optional bank. Use a trusted build and its matching checkout.

### Memory checks

The supervisor needs one adapter with complete AMD ADL telemetry. Use only
a single discrete GPU. HIP ordinals and ADL indices can differ. The launcher
relies on your choice of physical HIP device. It checks four snapshots
one second apart before and after file verification. All numbers below
are MiB. Windows commit headroom is the system commit limit minus current
commit. Free physical RAM is a separate constraint.

| Profile | Minimum commit headroom | Minimum available RAM | Initial dedicated VRAM in use |
| --- | ---: | ---: | ---: |
| DFlash2 | 23,552 | 8,192 | < 3,500 |
| Plain | 21,760 | 8,192 | < 3,500 |
| MTP | 23,040 | 8,192 | < 3,500 |
| 64K | 21,680 | 8,800 | < 2,700 |

GPU activity must stay below 25% and the hot spot below 106 °C at startup.
Allow at least 20,480 MiB
free on the system, temporary, Caldera and model volumes. A Windows job
contains the server and its descendants. During serving, the supervisor
samples roughly twice per second. It ends this server tree on lost
telemetry, commit headroom below 3,584 MiB, disk space below 8,192 MiB,
four consecutive readings below 512 MiB available RAM, or a GPU hot spot
of 106 °C or more. A shutdown can interrupt an answer. Sampling leaves
time for rapid allocation spikes between checks. The launcher leaves the
page file, power settings and other running applications alone.

## Short prompts

**Historical comparison with fixed 256-token blocks.** One RX 9070 XT
(16 GiB), Windows 11, 32 GiB RAM, HIP 7.2.1, one user, context 1,024.
Each row covers 164 HumanEval tasks in each of four fresh processes.
Both [A](https://github.com/casanovaalonso/caldera/commit/cba7971822997ee262d44324063d8b1828bb8ac1)
and [B](https://github.com/casanovaalonso/caldera/commit/ba09594d9f6429f7a03a2ebd72b09a8028b13801)
used `--mmap-experts`. B adds compact H64 expansion for the validated mixed
layout, a separate expansion ring and the cancellation fix. Q4 math and
model weights stay the same. See the [reader design](https://github.com/casanovaalonso/caldera/blob/ba09594d9f6429f7a03a2ebd72b09a8028b13801/docs/model-file/trellis-h64-prefill.md).

| Mode | First token, median ms | First token, p95 ms | Prefill, total s | Requests, total s | Stream, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2 | 1,985.8 → 283.5 | 3,279 → 484 | 349.16 → 48.70 | 401.93 → 100.62 | 252.66 → 252.89 |
| Calibrated MTP | 1,938.0 → 400.3 | 3,200 → 698 | 341.86 → 69.93 | 407.24 → 134.59 | 201.48 → 201.12 |
| Plain | 1,790.4 → 276.7 | 3,015 → 470 | 316.88 → 47.61 | 443.66 → 173.56 | 101.744 → 101.739 |

The main gain came before the first token. DFlash2 saved **301.31 seconds**
over a pass. Each comparison averages two process statistics per arm in
A-B-B-A order. Times exclude process startup and a 177-token warmup.
The client timed the native `GEN` request through the first visible ID
and `DONE`. Streaming counts subsequent visible tokens. The native panel
used greedy decoding, `--eos-ids 248044,248046` and a 512-token generation
limit. Prompt caching and suffix drafting were off.
[The earlier resident measurements](qwen4-results.md#mixed-275)
ran separately. Even the control streamed at a different speed, so these
panels cannot isolate the effect of mapping.

All twelve runs agreed on 12,936 IDs, 158 stops and six length limits
per pass. HumanEval stayed at **141/164**, with the same 23 failures.
Separate direct scoring checks matched the reference FP32 log-probability
rows across the vocabulary. Perplexity was **4.975407446** on 8,128
predictions. The MMLU development subset scored **372/456**. KL between
the two readers was zero on the compared rows. The earlier **0.10889**
compares the quantized model with BF16. These checks cover measured
positions and greedy generation.

The reader drains pending copies and computation before returning borrowed
buffers on cancellation. In the recorded checks with B, each decoder
handled interruption both during prefill and during generation, then
answered another request. There were six native stops and six HTTP
disconnects across the three modes with prompt caching disabled.

[Per-task CSV](../results/qwen4-caldera/prefill-d275-mapped.csv) ·
[Build hashes and process statistics](../results/qwen4-caldera/prefill-d275-mapped.json) ·
[Replay instructions](qwen4-results.md#reproduction)

## Long prompts

**Current native retrieval test.** On [Caldera 34b974a](https://github.com/casanovaalonso/caldera/commit/34b974aca9b96f469eff3a380ab0b5b67aff9e55),
the rebuilt 2.75 model selected a 1,024-token block at context 66,560
with plain decoding, automatic expert caching and prompt caching off.
For three 65,536-token prompts the median time to first token was
**18.47 seconds**. All three retrieval checks passed. This [Radeon
test](qwen4-radeon.md) used the native protocol with no prefix reuse.

**Historical HTTP session.** The following measurements used
[Caldera ba09594](https://github.com/casanovaalonso/caldera/commit/ba09594d9f6429f7a03a2ebd72b09a8028b13801)
with fixed 256-token blocks and prefix caching. The first request
included deferred loading. The timing and workload differ from the
native retrieval test above.

The `64k` profile allows **65,536 formatted input tokens** plus a budget of
4,096 output tokens. Include the system message, template, tool definitions
and prior turns in the input count. The server requires
`input + output + 8 ≤ 70,144`. A single recorded project session used
12 code files or fragments and three synthetic headers near the beginning,
middle and end. The first two replies each retrieved three different values
correctly. A fresh conversation reused zero tokens.

| HTTP request | Formatted input | Reused tokens | First token | Completion | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read project | 65,547 | 0 | 146.146 s | 146.361 s | 23 |
| Follow-up | 65,620 | 65,569 | 0.189 s | 0.364 s | 20 |
| Fresh conversation | 37 | 0 | 0.117 s | 0.134 s | 3 |

The service took 20.64 s to become available before the first timed HTTP
request. The request included deferred engine loading. Keep the system
prompt and earlier messages unchanged and append turns to preserve the
common prefix. The follow-up processed only **51 new tokens**. This
[recorded session](../results/qwen4-caldera/d275-64k.json) demonstrates
retrieval and reuse. It did not exercise a 4,096-token answer or general
repository editing. Use greedy Chat Completions with `temperature=0` and
`reasoning_effort="none"` to match the request settings.

The long profile uses direct generation, `--prompt-cache 1`,
`--turn-token -1` and `--prompt-cache-root 0`. The usual cache cuts changed
4 of 12 pilot answers. Keeping these settings together preserved the
measured greedy outputs. The checkpoint pool is 200 MiB. Inactive conversation
storage is disabled by the high token threshold together with zero RAM
and disk budgets. Avoid reducing the expert slots to make room. Computing
missing experts on the CPU changed outputs in a pilot.

With this larger window configured, all 164 **short** HumanEval answers
still matched, including stops. Median first-token latency rose from
about 277 to 479 ms and direct streaming fell from about 102.8 to
86.95 tok/s. The window and cache settings changed together. Long-context
MMLU, perplexity and KL remain unmeasured.

During the project session, device-wide dedicated VRAM peaked at
15,368 MiB, free RAM reached a minimum of 7,676 MiB and Windows commit
headroom fell to **3,841 MiB**, only 257 MiB above the cutoff. Close
memory-intensive applications before starting. Keep the short profile
for routine prompts.
