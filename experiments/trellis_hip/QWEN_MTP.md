# Qwen4 MTP on Pumita 2.25 and 2.75

This study used [Caldera 69506e7](https://github.com/casanovaalonso/caldera/tree/69506e79e69c520896ac351242717c1beb980337).
That reader shared H64 weights across pairs of rows and used the preceding
draft's residual for subsequent serial proposals on HIP. The replay fixes
`--prefill 256`. For automatic prefill and current performance, see the
[Radeon benchmarks](../../docs/qwen4-radeon.md).

## Download the calibrated weights

[Choose the 2.25 or 2.75 pair and run it directly](../../docs/qwen4-mtp.md).
Each Hugging Face repository has an `mtp/` directory with a complete
rebuilt model and the same calibrated bank. For the embedded Q2_0 row,
use the rebuilt model alone with `--rebuilt --mode q2`. For calibrated
H64 use `--rebuilt --mode cal --bank ./weights/mtp/cal.bin`. The conversion
and calibration instructions below are for reproducing the weights.

## Results with the 69506e7 reader

Windows 11, RX 9070 XT 16 GiB, HIP 7.2.1, FP16 KV, context 1,024,
direct PLE, 10,240 expert slots, no spill or prompt cache. One new
process per cell, five [Qwen4-HIP tasks](QWEN_LIVE.md) in order,
temperature zero, natural stop or task cap. MTP uses a four-token
window, up to three proposals, with suffix drafting disabled.
The cells show **stream tok/s** and accepted/offered draft tokens.
The rows labelled "Published" use the original packs at the model
repository roots. "Rebuilt" refers to the models under `mtp/`.

| Weights and mode | Pumita 2.25 | Pumita 2.75 |
| --- | ---: | ---: |
| Published, speculation off | 106.77 | 107.76 |
| Published, built-in MTP | **165.57** · 359/516 | **167.61** · 342/495 |
| Rebuilt MTP, embedded Q2_0 | 192.69 · 414/524 | 199.94 · 409/510 |
| Rebuilt MTP, H64 | 188.16 · 420/516 | 206.40 · 410/493 |
| Rebuilt MTP, calibrated H64 | 195.23 · 419/508 | 208.51 · 414/493 |
| Rebuilt MTP, Q4 | 195.29 · 418/515 | 201.23 · 414/491 |

All 60 output ID sequences, including any stop token, matched their
own target's greedy reference. Divide the sum of visible tokens after
the first in each answer (589 or 573) by the sum of stream times after
the first token. Prefill, model load and stop IDs are excluded. These
are single local checks. Small differences in throughput can reverse.

[Saved results](../../results/qwen4-caldera/mtp.json) include per-prompt
times, hashes, windows, proposals and acceptance for this build under
`release`. Older spec 8 runs include [a different reader](QWEN_LIVE.md)
and [fixed-length regression prompts](QWEN_SPEC.md).

## Replay the downloads

The two commands below replay the **original pack** from the repository
root. Follow the [Windows build and pack selection](../../docs/qwen4-amd-windows.md)
through the model hash check. For a rebuilt model from `mtp/`, set
`$model` to that file and add `--rebuilt` to both commands. Stay in the
Pumita root, close other GPU workloads and choose a fresh output
directory for each run.

```powershell
$env:HIP_VISIBLE_DEVICES = '0'
$tools = 'experiments/trellis_hip'
$replay = "$tools/qwen4_mtp_replay.py"
$common = @('--engine', $engine, '--engine-sha256', $engineHash, '--pack', $pack)
& $python -EBs $replay @common --model $model --mode plain --out "plain-$pack"
if ($LASTEXITCODE) { throw 'Plain replay failed' }
& $python -EBs $replay @common --model $model --mode q2 --out "stock-$pack"
if ($LASTEXITCODE) { throw 'MTP replay failed' }
```

The runner pins both model hashes and the expert profile, checks the
prompt fixture and compares each response hash with the plain baseline.
Use `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0` for the
same draft settings in the server. Keep `--spec 0` for plain decoding.

## Optional rebuild from Qwen BF16

Use Python 3.12 with NumPy and the Hugging Face CLI. Allow space for
three source shards and another full pack. Keep the original file.
The converter verifies the [source manifest](qwen4_mtp_sources.json)
and all 31 MTP tensors. It converts the dense tensors, six FP8 matrices
and Q2_0 expert section, updates metadata and checks the complete output
digest. The target model and draft vocabulary are preserved. Q2_0 refers
to the conversion performed here. The source checkpoint is BF16.

```powershell
& $python -I -m pip install numpy huggingface_hub
if ($LASTEXITCODE) { throw 'Rebuild dependency installation failed' }
$hf = (Resolve-Path .venv/Scripts/hf.exe -ErrorAction Stop).Path
& $hf download Qwen/Qwen4-35B-A3B config.json model-00031-of-00033.safetensors model-00032-of-00033.safetensors model-00033-of-00033.safetensors --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir ./mtp-source
if ($LASTEXITCODE) { throw 'Source download failed' }
$sourceArgs = @('--caldera', $c, '--checkpoint', './mtp-source')
$rebuilt = "rebuilt-$pack.basalt"
& $python -EBs "$tools/qwen4_mtp_rebuild.py" @sourceArgs --model $model --pack $pack --out $rebuilt
if ($LASTEXITCODE) { throw 'Rebuild failed' }
& $python -EBs $replay @common --model $rebuilt --rebuilt --mode q2 --out "rebuilt-q2-$pack"
if ($LASTEXITCODE) { throw 'Rebuilt replay failed' }
```

## Alternative draft experts

Only the draft layer changes. The Q4 encoder runs on the CPU. H64 needs
the [HIP encoder](QWEN_H64_BUILD.md) and its matching table. Set
`$encoder` to the directory containing `trellis_tiled.dll`. The reference
encoder digest is pinned. Supply `--encoder-sha256` for a verified local
build and `--bank-sha256` for a separately verified bank if it differs.
The runner sets `BASALT_QWEN4_MTP_BANK` for one process and checks the
reader's startup log. Each bank can be reused with both rebuilt packs.

```powershell
& $python -EBs "$tools/qwen4_mtp_encode.py" @sourceArgs --q4 --out q4.bin
if ($LASTEXITCODE) { throw 'Q4 encode failed' }
& $python -EBs $replay @common --model $rebuilt --rebuilt --mode q4 --bank q4.bin --out "q4-$pack"
if ($LASTEXITCODE) { throw 'Q4 replay failed' }
& $python -EBs "$tools/qwen4_mtp_encode.py" @sourceArgs --encoder $encoder --out h64.bin
if ($LASTEXITCODE) { throw 'H64 encode failed' }
& $python -EBs $replay @common --model $rebuilt --rebuilt --mode h64 --bank h64.bin --out "h64-$pack"
if ($LASTEXITCODE) { throw 'H64 replay failed' }
```

## Calibration experiment

We collected 9,111 draft steps from 48 prefixes with the rebuilt 2.25
target and uncalibrated H64 draft experts. Each prefix took 128 tokens
from fit window `17*i + 2` and generated up to 192. The eight selected
experts per row yielded 72,888 routes. We rounded activations to BF16,
estimated moments on routed rows and re-encoded 249 experts. Seven
unseen experts retained the identity moment. Both targets used this
same bank.

A separate instrumented build ran Q2, H64, calibrated H64 and Q4 in
forward then reverse order. The table shows two-run mean tok/s and
acceptance on the five tasks, followed by one run on eight held-out
continuations. All 144 responses matched the corresponding plain IDs.
The [run data](../../results/qwen4-caldera/mtp.json) distinguish this
engine under `experiment`.

| Panel | Pack | H64 | Calibrated H64 |
| --- | --- | ---: | ---: |
| Five tasks | 2.25 | 197.55 · 81.40% | 195.99 · 82.48% |
| Five tasks | 2.75 | 206.75 · 83.16% | 208.75 · 83.98% |
| Held out | 2.25 | 149.95 · 61.49% | 150.50 · 59.25% |
| Held out | 2.75 | 161.38 · 62.52% | 159.92 · 62.16% |

On 2.25, 419/508 is a higher acceptance percentage than 420/516,
but it took 189 verification windows instead of 185. Calibration did
not consistently improve speed or held-out acceptance.

### Recreate a calibration trace

Exact reproduction requires the original [fit export](QWEN_BF16_CORPUS.md),
which is not bundled. The [trace patch](qwen4_mtp_trace.patch) is for
a separate disposable Caldera checkout at `69506e7`.
Apply it with `git -C $traceCheckout apply (Resolve-Path "$tools/qwen4_mtp_trace.patch")`.
Repeat the Windows build with that checkout and a fresh build directory,
saving its executable and digest as `$traceEngine` and `$traceHash`.
Use the rebuilt uniform pack and the identity H64 bank. Capture writes
router inputs and expert IDs to disk, synchronizing every draft step.
Use only calibration data here and keep the trace private.

```powershell
& $python -EBs $replay --engine $traceEngine --engine-sha256 $traceHash --pack uniform --model rebuilt-uniform.basalt --rebuilt --mode h64 --bank h64.bin --fit ./corpus/fit.i32 --out capture
if ($LASTEXITCODE) { throw 'Capture failed' }
& $python -EBs "$tools/qwen4_mtp_encode.py" @sourceArgs --encoder $encoder --capture ./capture/fit.rows --out cal.bin
if ($LASTEXITCODE) { throw 'Calibration failed' }
& $python -EBs $replay @common --model $rebuilt --rebuilt --mode cal --bank cal.bin --out "cal-$pack"
if ($LASTEXITCODE) { throw 'Calibrated replay failed' }
```

Use the ordinary reader for timing. The reference trace, encoder and bank
digests and per-expert counts are under `calibration` in the saved results.
