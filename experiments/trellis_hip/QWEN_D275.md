# D275 for Qwen4-35B-A3B on AMD

[Download the mixed pack](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera/blob/main/Qwen4-H64-Mixed-3x275.basalt)
for the [mixed Caldera reader](https://github.com/casanovaalonso/caldera/blob/374cd6670a7bfdaaecdc72fb30dbb2bde7bf3f5d/docs/trellis-h64-mixed.md).
The pack is 27,337,869,216 bytes. Its SHA-256 is
`e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23`.

D275 uses 2.7500305 bits per **routed expert weight** including headers.
The 11,073,085,440-byte expert section covers 40 layers. In each layer,
rank experts by calibration frequency. The first 32 use scalar Q4 for
gate, up and down, the next 96 use Q4 only for down, and the remaining
128 use circular H64 throughout. Q4 is encoded directly from BF16.
For the [encoding recipe](QWEN_H64_MIXED.md), use `--premium 128 --full 32`
during encoding and `--premium 128` at assembly. The router and placement
profile have different roles and are independent of these quotas.

## Download and serve

Use a fresh x64 Visual Studio developer PowerShell with Python 3.12,
CMake, Ninja, the Hugging Face CLI and a configured HIP 7.2.1 development
SDK. Follow the [Windows build guide](QWEN_H64_WINDOWS.md) to set
`HIP_PATH` and build Caldera. Use the mixed reader revision below.
Start in the Quantizame Esta checkout with Caldera in a sibling directory.

```powershell
hf download casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera Qwen4-H64-Mixed-3x275.basalt --local-dir ./weights
git clone https://github.com/casanovaalonso/caldera.git ../caldera
git -C ../caldera checkout 374cd6670a7bfdaaecdc72fb30dbb2bde7bf3f5d
$c = (Resolve-Path ../caldera).Path
$b = Join-Path $PWD build/caldera-h64-hip721
python -EBs experiments/trellis_hip/build_qwen_caldera.py --caldera $c --sdk $env:HIP_PATH --out $b
if ($LASTEXITCODE) { throw 'Caldera build failed' }
$model = (Resolve-Path ./weights/Qwen4-H64-Mixed-3x275.basalt).Path
& "$b/trellis_h64_cpu.exe" --verify-mixed $model
if ($LASTEXITCODE) { throw 'Mixed layout validation failed' }
$engine = Join-Path $c bin/basalt.exe
$engineHash = (Get-Content "$b/h64-build.json" -Raw | ConvertFrom-Json).$engine
if (!$engineHash) { throw 'Missing engine hash' }
$launch = @(
    '--local', '--pack', 'd275', '--control',
    '--engine', $engine, '--engine-sha256', $engineHash,
    '--model', $model, '--profile', "$c/data/profiles/qwen4exp-40x256.prof",
    '--hip-bin', "$env:HIP_PATH/bin", '--hip-visible-devices', '0', '--gpu', '0'
)
python -EBs experiments/trellis_hip/serve_qwen_h64.py @launch --check-only
if ($LASTEXITCODE) { throw 'Input verification failed' }
# Use a new directory for the fixed-panel regression.
python -EBs experiments/trellis_hip/serve_qwen_h64.py @launch --smoke results/d275-smoke
if ($LASTEXITCODE) { throw 'D275 smoke regression failed' }
python -EBs experiments/trellis_hip/serve_qwen_h64.py @launch
```

The D275 smoke uses its own pinned fixture: the warmup and four fixed-prefix
requests from two matching direct-PLE runs. It checks the mixed-pack INFO label,
full residency, protocol and 2,112 output IDs by SHA-256. The four measured
hashes match this repository's `results/qwen4-caldera/d275.json`. The smoke
requires the control profile and uses stop ID 248319 to match those historical
runs; normal D275 serving still uses 248046. The optional `--historical-stdout PATH` accepts archived server output for the
selected pack; all historical IDs must first match that pack's fixture hashes.
On a mismatch it can report the first differing token. A different
build or runtime may fail this exact historical regression; a CPU test does
not establish GPU parity.

Replace the physical device index 0 with the HIP ordinal of your RX 9070 XT.
The launcher checks the engine, runtime libraries, profile and full model
digest. It starts a local text protocol on stdin/stdout. After READY,
enter `GEN 32 temperature=0 1,2,3` for a basic token check and `QUIT`
after DONE. D275 uses context 1024, prefill chunks of 256, direct PLE,
no speculation, no prompt reuse and the end-of-message ID 248046.
The uniform regression fixture and its fixed-length stop ID are separate.

## Development measurements

Windows x64, one Radeon RX 9070 XT 16 GiB, 32 GiB host RAM, HIP 7.2.1.
[Recorded timings and hashes](../../results/qwen4-caldera/d275.json)
identify the binary and the packs. The benchmark executable was built
from a working tree before the mixed reader commit and reported
`751c395a09-dirty`. The reader source landed in `18cbd60`.
A fresh build can have a different digest.

| Pack | Perplexity | KL from BF16, nats | MMLU correct / 456 | Decode tok/s, RAM PLE |
|---|---:|---:|---:|---:|
| Uniform H64 | 4.99997 | 0.16817 | 369 | 104.49 |
| D275 | 4.97541 | 0.10889 | 372 | 92.88 |
| STQ | 4.94361 | 0.07902 | 373 | 89.75 (one run) |

Perplexity and KL use 8,128 forced positions from development windows
64–127 with context 512. The zero-shot MMLU subset has eight questions
per subject. These reused development data cannot establish equivalence.
The full MMLU test and long contexts were outside the evaluation.

For throughput, each fresh process generated 64 warm-up tokens on row 4,
then 512 greedy tokens on each of rows 0–3 with 128-token inputs and
stop ID 248319. Divide total measured tokens by total decode seconds.
Two launches per configuration were scheduled in reverse order on the
second pass. The second STQ run stopped during warm-up under memory
pressure. Background tasks interrupted the schedule. Treat rates as
descriptive. The four measured sequences for each of STQ and uniform H64
matched their respective [historical hashes](../../results/qwen4-caldera/decode-512.json).

D275 with direct reads of the per-layer embedding table (PLE) produced
93.39 decode tokens/s and 76.00 output tokens/s including prompt time.
All four D275 launches matched token for token on the fixed inputs.
Locking the 10.73 GiB table in RAM gave no clear speed advantage. An
initial automatic-prefill run and a separate RAM chat test were cancelled
under memory pressure. Use direct reads on similar shared systems.
