# Run Qwen4 with Pumita on Windows

[Current Radeon measurements](qwen4-radeon.md) · [Historical quality and timing results](qwen4-results.md)

Build the reader once for both packs. For a new installation, follow
[Prepare the build](#prepare-the-build), then [choose a rebuilt model and
decoder](qwen4-mtp.md#download-one-pair). The remaining steps on this page
cover the original files and their fixed regression prompts. For optional
Windows memory supervision on 2.75, see the [profile guide](qwen4-d275.md).

[Build once](#prepare-the-build) · [Download or reuse](#download-one-pack) · [Verify](#select-the-physical-gpu-and-verify) · [Chat](#chat-over-http) · [Restart](#restart-in-a-new-terminal)

One Caldera build serves either **Pumita 2.25 (uniform H64)** (25.32 GB) or **Pumita 2.75 (mixed D275)**
(27.34 GB). Both are self-contained `.basalt` model files. Running one
requires the HIP reader and server, with no separate tokenizer, calibration
data, PyTorch, Vulkan SDK or llama.cpp installation.

Tested on native Windows 11 x64, one RX 9070 XT (gfx1201, 16 GiB),
32 GiB system RAM and AMD display driver **32.0.32031.5009**.
The driver version identifies the test system. **7.2.1** refers to the
ROCm/HIP development SDK. The build targets gfx1201 only.
Allow space for the SDK, build tree, one pack and download cache on an SSD.

## Existing installations

Each Pumita release has the same bytes as its original file. Keep the
filename and location you already use. After building the reader, run
[the pack selection block](#download-one-pack) with the matching `$pack`
and the full path in `$existing`. Both packs use the control profile here.

| Previous filename | Current filename | PowerShell selection |
| --- | --- | --- |
| `Qwen4-35B-A3B-Trellis-H64.basalt` | [`Qwen4-35B-A3B-Pumita-2.25bpw.basalt`](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) | `$pack = 'uniform'` |
| `Qwen4-H64-Mixed-3x275.basalt` | [`Qwen4-35B-A3B-Pumita-2.75bpw.basalt`](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) | `$pack = 'd275'` |

The [original downloads](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Trellis-H64-Caldera/tree/main) remain available for pinned
workflows. If your clone points to the former GitHub repository, run
`git remote set-url origin https://github.com/casanovaalonso/pumita.git`
from that checkout. Its directory can keep its existing name. Adjust sibling
paths in examples if needed.

## Prepare the build

Use an AMD driver compatible with your card and SDK. Install Git, CPython 3.12 x64 with the Python launcher, Visual Studio
C++ Build Tools with the Windows SDK, CMake 3.24+ and Ninja. Use **x64
Developer PowerShell** with MSVC (`cl`), CMake and Ninja on PATH.
Run `Get-Command cl, dumpbin, cmake, ctest, ninja, git, py` to check the shell.
The reference build used MSVC 14.50 and AMD Clang 22. Check
[AMD's Windows setup](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html)
for driver compatibility. The commands below install the pinned AMD SDK
packages into a dedicated environment.

Start in a short, writable folder with no spaces. Run the blocks in order
in the same shell unless explicitly directed otherwise. The commands
clone the default branches. The automatic prefill examples use the
[Caldera fork at 34b974a](https://github.com/casanovaalonso/caldera/tree/34b974aca9b96f469eff3a380ab0b5b67aff9e55).
Uncomment the `git -C caldera` line to pin that revision in a fresh clone.
Use one build tree per Caldera checkout. The executable lives in the checkout's
`bin` folder even if you change the build directory.

The recipe enables both packed readers. The build script itself defaults
both switches to off. Keep the corresponding switch enabled for automatic
H64 prefill on your pack.

```powershell
git clone https://github.com/casanovaalonso/pumita.git
if ($LASTEXITCODE) { throw 'Pumita clone failed' }
git clone https://github.com/casanovaalonso/caldera.git
if ($LASTEXITCODE) { throw 'Caldera clone failed' }
# git -C caldera switch --detach 34b974aca9b96f469eff3a380ab0b5b67aff9e55
Set-Location pumita
$exactPrefill = $true  # Uniform 2.25
$d275Prefill = $true   # Mixed 2.75
py -3.12 -m venv .venv
if ($LASTEXITCODE) { throw 'Python 3.12 environment creation failed' }
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -I -m pip install setuptools==80.10.1 wheel
if ($LASTEXITCODE) { throw 'setuptools installation failed' }
& $python -I -m pip install --no-deps --no-build-isolation --require-hashes -r requirements/h64-rocm721-win.lock
if ($LASTEXITCODE) { throw 'SDK installation failed' }
& $python -B -m rocm_sdk init
if ($LASTEXITCODE) { throw 'SDK initialization failed' }
$env:HIP_PATH = (& $python -B -m rocm_sdk path --root).Trim()
if ($LASTEXITCODE -or !$env:HIP_PATH) { throw 'SDK path query failed' }
$env:PATH = "$env:HIP_PATH/bin;$env:HIP_PATH/lib/llvm/bin;$env:PATH"
$c = (Resolve-Path ../caldera).Path
$b = Join-Path $PWD 'build/caldera-h64-hip721'
$options = @()
if ($exactPrefill) { $options += '--exact-prefill' }
if ($d275Prefill) { $options += '--d275-prefill' }
& $python -EBs experiments/trellis_hip/build_qwen_caldera.py --caldera $c --sdk $env:HIP_PATH --out $b @options
if ($LASTEXITCODE) { throw 'Caldera build or CPU checks failed' }
$engine = Join-Path $c 'bin/basalt.exe'
$engineHash = (Get-Content "$b/h64-build.json" -Raw | ConvertFrom-Json).$engine
if (!$engineHash) { throw 'Missing built engine hash' }
```

To switch modes later, stop the server, set either variable to `$true` or
`$false` in this shell and rerun the lines from `$options = @()` through
the hash check. The script resets both CMake options on each run. Check
`exact_prefill` and `d275_prefill` in `$b/h64-config.json`. The [HIP parity checks](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/model-file/trellis-h64-prefill.md#verify-on-the-gpu)
are available once you have a verified model path.

Confirm `AUTO -> 4 for gfx1201` in the configure log. The script selects HIP, gfx1201 and Qwen4, stages the matching HIP runtime
beside the executables, checks imports, runs CPU checks and records hashes.
Use a new build tree when changing SDK or source. It does not prove GPU
parity. See the [detailed build guide](../experiments/trellis_hip/QWEN_H64_WINDOWS.md).

### Automatic prefill

For one active request on one gfx1201 GPU, omit `--prefill` or pass
`--prefill auto`. With the matching reader enabled, the server limits the
block to 4,096 tokens and the configured context. At startup it accounts
for the pack, expert cache, active drafter, verifier and available VRAM.
It can reserve a smaller workspace or borrow expert slots. Short prompts
can use smaller blocks. The context limit still applies to the whole request.

Check the engine log after the first request. `H64 prefill auto` reports
the cap, drafter and allocation mode. `prompt chunk auto` reports the
selected block. A 1,024-token context limits the block to 1,024. To try
longer prompts, raise `--max-context` in the chat command and check both
the selected block and the number of expert slots again.

A numeric argument such as `--prefill 256` keeps the manual setting used
in [earlier measurements](qwen4-results.md#prefill). Remove it from old
chat commands to enable automatic selection. `auto:N` uses Caldera's
generic policy, which can exceed the packed reader's 4,096-token limit.
See [Caldera's selection rules](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/model-file/trellis-h64-prefill.md#automatic-block-size).

**For DFlash2 or calibrated MTP**, switch now to the [download and chat instructions](qwen4-mtp.md#download-one-pair).
The standard download, smoke and restart commands below pin the original
model files. You only need one variant.

## Download one pack

Edit the first two lines and run the whole block in the build shell.
Choose `uniform` for 2.25 or `d275` for 2.75.

- For a new download, leave `$existing` empty. The block installs the
  [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
  and downloads the selected file into `weights`.
- If you already downloaded the file from Hugging Face, set `$existing`
  to its full path, for example `$existing = 'D:\Models\Qwen4-H64-Mixed-3x275.basalt'`
  for `d275`. This checks the file in place without installing the CLI or downloading it again.

```powershell
$pack = 'd275' # 'uniform' for 2.25, 'd275' for 2.75
$existing = '' # Full path to an existing .basalt file, or empty to download
if ($pack -eq 'd275') {
    $repo = 'casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw'
    $revision = '9e708489955a6a05e8de3a15028e3c99ff9ecf8a'
    $file = 'Qwen4-35B-A3B-Pumita-2.75bpw.basalt'
    $expected = 'e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23'
} elseif ($pack -eq 'uniform') {
    $repo = 'casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw'
    $revision = '44417fb084ab5f0c48e40c7c23231a4e2ea079b8'
    $file = 'Qwen4-35B-A3B-Pumita-2.25bpw.basalt'
    $expected = '26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3'
} else { throw 'Choose d275 or uniform' }
if ($existing) {
    $model = (Resolve-Path -LiteralPath $existing -ErrorAction Stop).Path
} else {
    & $python -m pip install -U huggingface_hub
    if ($LASTEXITCODE) { throw 'Hugging Face CLI installation failed' }
    $hf = (Resolve-Path .venv/Scripts/hf.exe -ErrorAction Stop).Path
    & $hf download $repo $file --revision $revision --local-dir ./weights
    if ($LASTEXITCODE) { throw 'Download failed' }
    $model = (Resolve-Path -LiteralPath (Join-Path 'weights' $file) -ErrorAction Stop).Path
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $model -ErrorAction Stop).Hash -ne $expected) { throw 'Pack hash mismatch' }
Write-Output $model
```

The SHA-256 check reads the whole file. Keep the printed path for restarts.

## Select the physical GPU and verify

Read `device#` beside **AMD Radeon RX 9070 XT** in the unmasked listing.
If your PC has an integrated GPU too, check the PCI bus ID. `--gpu 0` below is the
logical index after exposing exactly that one physical device. Check the
name and PCI identity in the engine logs as well.

```powershell
Remove-Item Env:HIP_VISIBLE_DEVICES,Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL -ErrorAction SilentlyContinue
& "$env:HIP_PATH/bin/hipInfo.exe"
if ($LASTEXITCODE) { throw 'HIP device query failed' }
```

Set `$physical` to the ordinal you just found. A first run uses the
control profile for both packs. Use a fresh output directory for each smoke.

```powershell
$physical = '0' # Replace with the observed HIP ordinal.
$experts = Join-Path $c 'data/profiles/qwen4exp-40x256.prof'
$launch = @('--local', '--pack', $pack, '--control',
    '--engine', $engine, '--engine-sha256', $engineHash,
    '--model', $model, '--profile', $experts, '--hip-bin', "$env:HIP_PATH/bin",
    '--hip-visible-devices', $physical, '--gpu', '0')
& $python -EBs experiments/trellis_hip/serve_qwen_h64.py @launch --check-only
if ($LASTEXITCODE) { throw 'Input verification failed' }
& $python -EBs experiments/trellis_hip/serve_qwen_h64.py @launch --smoke "build/smoke-$pack-01"
if ($LASTEXITCODE) { throw 'Smoke failed; inspect result.json and server logs' }
```

`--check-only` checks pinned pack, profile, SDK DLLs and the recorded engine
hash without starting the GPU. The smoke runs five fixed requests and checks
2,112 output IDs against the fixture for the chosen pack, the device/runtime,
protocol and expert slot count. A mismatch fails the smoke. Check the
logs for the cause. The launcher passes `--prefill 256` for D275 and
leaves the block automatic for uniform H64. D275 smoke uses stop ID 248319
for that fixture. Ordinary D275 serving uses 248046. The optional
`--historical-stdout PATH` authenticates a matching archived output before
reporting the first differing ID. See [uniform regression](../experiments/trellis_hip/QWEN_H64_SERVE.md#five-request-regression)
and [D275 details](../experiments/trellis_hip/QWEN_D275.md).

## Chat over HTTP

Once the smoke passes, start the local HTTP server. The server reads
the tokenizer from the pack. The example request below checks the text
path separately from the fixed-token regression.

```powershell
& $python -m pip install -r "$c/requirements.txt"
if ($LASTEXITCODE) { throw 'Server dependency installation failed' }
$env:HIP_VISIBLE_DEVICES = $physical
Remove-Item Env:BASALT_QWEN4_MTP_BANK -ErrorAction SilentlyContinue
& $engine serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill auto --prompt-cache 0 --spec 0 --kv fp16 --ple-io direct --alias qwen4
```

To try speculative decoding, replace `--spec 0` in the server command
with `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0`.
Both packs include the draft weights. For the exact token inputs, timings
and optional BF16 rebuild, see the [five-task replay](../experiments/trellis_hip/QWEN_MTP.md).
Leave `BASALT_QWEN4_MTP_BANK` unset for the original downloads.
Specify the drafter explicitly. The [older DFlash2 test](../experiments/trellis_hip/QWEN_SPEC.md)
predates the prompt handling fix. See [decoder options](qwen4-mtp.md#choose-a-decoder)
for the rebuilt models.
Keep the regression command unchanged.

When the server is ready, open [the local interface](http://127.0.0.1:8080/)
or send a request from a **second PowerShell** on this PC.

```powershell
$body = @{ model = 'qwen4'; messages = @(@{role='user'; content='Say hello in one short sentence.'}); max_tokens = 64; temperature = 0 } | ConvertTo-Json -Depth 6
$response = Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
$response.choices[0].message.content
```

An earlier check returned `Hello!` on both packs. A chat answer can vary. The server
listens only on this computer. Use Ctrl+C in the first shell to stop it.
See [Caldera's server guide](https://github.com/casanovaalonso/caldera/blob/34b974aca9b96f469eff3a380ab0b5b67aff9e55/docs/running.md)
for additional options.

## Restart in a new terminal

From the Pumita directory, set `$path` to the verified path printed during
[pack selection](#download-one-pack), including the original filename if
you reused a download. Set the same physical HIP ordinal as before.
The SDK and dependencies are already installed.

```powershell
$path = 'weights/Qwen4-35B-A3B-Pumita-2.75bpw.basalt' # Replace with your verified path
Remove-Item Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL,Env:BASALT_QWEN4_MTP_BANK -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = '0' # Your physical HIP ordinal
$model = (Resolve-Path -LiteralPath $path -ErrorAction Stop).Path
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:HIP_PATH = (& $python -B -m rocm_sdk path --root).Trim()
if ($LASTEXITCODE -or !$env:HIP_PATH) { throw 'SDK path query failed' }
$env:PATH = "$env:HIP_PATH/bin;$env:HIP_PATH/lib/llvm/bin;$env:PATH"
$c = (Resolve-Path ../caldera).Path
$experts = (Resolve-Path "$c/data/profiles/qwen4exp-40x256.prof").Path
& "$c/bin/basalt.exe" serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill auto --prompt-cache 0 --spec 0 --kv fp16 --ple-io direct --alias qwen4
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Missing DLL or incompatible HIP version | Restore the SDK paths, use the staged `amdhip64_7.dll` beside the executable and rebuild in a fresh directory after changing SDKs. |
| Cannot load the pack or the hash differs | Check the selected file and use the pinned reader with its level table. Keep the executable under Caldera's `bin` alongside the source checkout. |
| Memory pressure or expert spill | Keep `--ple-io direct` and context 1024. Direct reads leave the 10.73 GiB n-gram table on SSD. Close other GPU workloads before checking full residency. |
| Smoke failure or all-zero output | Keep `result.json`, `server.out` and `server.err` in the smoke directory. Check device, runtime and pack before interpreting timings. |
| The terminal shows `READY` and expects token IDs | Use `serve` for HTTP. The validation launcher uses `--serve`, the low-level stdin/stdout protocol. Send `QUIT` to stop it. |
