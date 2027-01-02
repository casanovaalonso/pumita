# Run Pumita with DFlash2 or calibrated MTP on Windows

[Current Radeon measurements](qwen4-radeon.md) · [Historical quality and timing results](qwen4-results.md)

Choose one row. The `.basalt` file is a complete model with the draft
layer rebuilt from the official Qwen checkpoint. **DFlash2, plain
generation and embedded MTP** use that file alone. **Calibrated MTP** also
uses the `cal.bin` draft experts in the same row. You can skip the original
download, BF16 shards, conversion and calibration.

| Pack | Complete model | Draft experts | Historical calibrated MTP, five tasks |
| --- | --- | --- | ---: |
| 2.25 | [Pumita-2.25-official-MTP.basalt](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/resolve/5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0/mtp/Pumita-2.25-official-MTP.basalt) · 25.32 GB | [cal.bin](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/resolve/5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0/mtp/cal.bin) · 216 MiB | 243.28 tok/s |
| 2.75 | [Pumita-2.75-official-MTP.basalt](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/resolve/09ecdc699bf9fc3da37c81871ecc34e1f95c0733/mtp/Pumita-2.75-official-MTP.basalt) · 27.34 GB | [cal.bin](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/resolve/09ecdc699bf9fc3da37c81871ecc34e1f95c0733/mtp/cal.bin) · 216 MiB | 241.31 tok/s |

Both copies of `cal.bin` are identical. We calibrated the draft experts on
Pumita 2.25 and tested the bank with both targets. The two rebuilt
models have distinct weights and checksums. Pair the bank only with the
rebuilt models in this table. The original packs at the repository roots
remain available for the standard regression and CLI.

## Build the reader once

Use the [Windows prerequisites and build](qwen4-amd-windows.md#prepare-the-build)
through the end of **Prepare the build**, then return here before “Download one pack”.
The recipe enables the 2.25 and 2.75 packed prefill readers together.
Use [Caldera 34b974a](https://github.com/casanovaalonso/caldera/tree/34b974aca9b96f469eff3a380ab0b5b67aff9e55)
or a later revision with [automatic H64 prefill](qwen4-amd-windows.md#automatic-prefill).
Keep the same PowerShell open at the Pumita
root. The commands below use the build's `$python`, `$engine`, `$engineHash`,
`$c` and `$env:HIP_PATH`. Close other model servers first.

## Download one pair

Choose `2.25` or `2.75`. Set `$includeBank = $true` to download the
bank for calibrated MTP. If you used the links instead, place the selected
files under `weights/mtp/`, set `$version` and skip the download commands.

```powershell
$version = '2.25'
$includeBank = $false  # Set to $true to use cal on either pack
$revisions = @{
    '2.25' = '5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0'
    '2.75' = '09ecdc699bf9fc3da37c81871ecc34e1f95c0733'
}
if (!$revisions.ContainsKey($version)) { throw 'Choose 2.25 or 2.75' }
& $python -m pip install huggingface_hub
if ($LASTEXITCODE) { throw 'Hugging Face CLI installation failed' }
$hf = (Resolve-Path .venv/Scripts/hf.exe -ErrorAction Stop).Path
$files = @("mtp/Pumita-$version-official-MTP.basalt")
if ($includeBank) { $files += 'mtp/cal.bin' }
& $hf download "casanovalonso/Qwen4-35B-A3B-Pumita-${version}bpw" @files --revision $revisions[$version] --local-dir ./weights
if ($LASTEXITCODE) { throw 'Download failed' }
```

## Choose a decoder

Start with `dflash2` for code, `plain` for brief replies or `mtp` to try
the embedded draft experts. Choose `cal` to use the external bank. To
compare prefill at different context sizes, see the [Radeon results](qwen4-radeon.md).

The table below records **historical decode rates** on the
[9e96993 reader](https://github.com/casanovaalonso/caldera/tree/9e96993a71435873b9560f974cb3a2f945b13ca4).
These rates exclude prompt processing.

| Pumita | Plain | Calibrated MTP | DFlash2 | DFlash2, 512 new tokens |
| --- | ---: | ---: | ---: | ---: |
| 2.25 | 121.03 | 243.28 | **292.11** | 235.50 |
| 2.75 | 116.16 | **241.31** | 227.55 | 206.99 |

The first three columns are five-task streaming tokens/s. The last is
engine decode tokens/s on four separate 128-token inputs. The short
test used the same rebuilt file in every mode. On 2.75, DFlash2 had the
[lowest total time on 164 tasks](qwen4-d275.md#short-prompts) in a separate
historical experiment that included prefill.

## Verify and start chat

Install the server dependencies once. Read the Radeon device number in
the output of `hipInfo.exe`, especially on PCs with an integrated GPU.

```powershell
& $python -m pip install -r "$c/requirements.txt"
if ($LASTEXITCODE) { throw 'Server dependency installation failed' }
Remove-Item Env:HIP_VISIBLE_DEVICES,Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL -ErrorAction SilentlyContinue
& "$env:HIP_PATH/bin/hipInfo.exe"
if ($LASTEXITCODE) { throw 'HIP device query failed' }
```

For 2.75 on a single RX 9070 XT, the [supervised launcher](qwen4-d275.md#launch)
adds memory checks and an optional 64K profile. Its profiles use fixed
256-token blocks. Use the manual launch below for automatic block sizing.
Choose one launch method.

Set `$physical` below to that device number. Checking the model hash
reads the entire file. The bank override applies only to this launch.
The example starts at 1,024 tokens of context. To allow longer prompts,
raise `$context`, for example to `17408`. Allow room for the chat template,
the response and the engine's eight-token margin.
Stop the server with Ctrl+C before changing models.

```powershell
$physical = '0'
$mode = 'dflash2'  # Or 'plain', 'mtp' or 'cal'
$context = 1024
$mapping = @()
if ($version -eq '2.75') { $mapping += '--mmap-experts' }
$hashes = @{
    '2.25' = '496135d9dde2ac065ca28f6be433a767fc6721ef8f6fde02d54b2e993a9e7bbf'
    '2.75' = '824b1df765aba14693e58b6e9163131bf7d93abdc9f2751703ec167aa69b18db'
}
$model = (Resolve-Path -LiteralPath "weights/mtp/Pumita-$version-official-MTP.basalt" -ErrorAction Stop).Path
$experts = (Resolve-Path -LiteralPath "$c/data/profiles/qwen4exp-40x256.prof" -ErrorAction Stop).Path
if (!$engineHash -or (Get-FileHash -LiteralPath $engine -Algorithm SHA256 -ErrorAction Stop).Hash -ne $engineHash) { throw 'Engine differs from the build record' }
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hashes[$version]) { throw 'Wrong MTP model' }
$bank = $null
switch ($mode) {
    'cal' {
        $bank = (Resolve-Path -LiteralPath 'weights/mtp/cal.bin' -ErrorAction Stop).Path
        if ((Get-FileHash -LiteralPath $bank -Algorithm SHA256 -ErrorAction Stop).Hash -ne 'e856dc9859e2451f9de97774ed0f602357e7feac27e2094c5094b992d2345e7e') { throw 'Wrong MTP bank' }
        $draft = @('--spec','4','--drafter','mtp','--mtp-max-t','4')
    }
    'dflash2' { $draft = @('--spec','8','--drafter','dflash2') }
    'mtp' { $draft = @('--spec','4','--drafter','mtp','--mtp-max-t','4') }
    'plain' { $draft = @('--spec','0') }
    default { throw 'Choose cal, mtp, dflash2 or plain' }
}
Remove-Item Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL -ErrorAction SilentlyContinue
$env:HIP_VISIBLE_DEVICES = $physical
$previousBank = $env:BASALT_QWEN4_MTP_BANK
try {
    $env:BASALT_QWEN4_MTP_BANK = $bank
    & $engine serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context $context --prefill auto --prompt-cache 0 --kv fp16 @draft @mapping --suffix-draft 0 --ple-io direct --alias qwen4
    if ($LASTEXITCODE) { throw 'Server stopped with an error' }
} finally {
    $env:BASALT_QWEN4_MTP_BANK = $previousBank
}
```

Open [local chat](http://127.0.0.1:8080/) once the server is ready.
The server prints an **engine log** path. After the first request, check
`H64 prefill auto` and `prompt chunk auto`. The two lines show the active
drafter, memory decision and selected block. Depending on free VRAM,
changing the decoder can change the block size. For `cal`, also look for
`external H64 expert bank, 884736 bytes per expert`. The rebuilt model
uses embedded Q2_0 draft experts if MTP is selected without a bank. A successful response by itself
does not confirm that the calibrated bank loaded.

For an API check, use a second PowerShell window.

```powershell
$body = @{ model = 'qwen4'; messages = @(@{role='user'; content='Say hello in one short sentence.'}); max_tokens = 64; temperature = 0 } | ConvertTo-Json -Depth 6
(Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

## Restart without downloading again

In a new PowerShell at the Pumita root, run this block, then repeat the
[verification and launch block](#verify-and-start-chat) starting at
`$physical`. Keep the selected files in `weights/mtp/`.

```powershell
$version = '2.25' # Select the installed model
$python = (Resolve-Path .venv/Scripts/python.exe -ErrorAction Stop).Path
$env:HIP_PATH = (& $python -B -m rocm_sdk path --root).Trim()
if ($LASTEXITCODE -or !$env:HIP_PATH) { throw 'SDK path query failed' }
$env:PATH = "$env:HIP_PATH/bin;$env:HIP_PATH/lib/llvm/bin;$env:PATH"
$c = (Resolve-Path ../caldera -ErrorAction Stop).Path
$engine = Join-Path $c 'bin/basalt.exe'
$engineHash = (Get-Content build/caldera-h64-hip721/h64-build.json -Raw | ConvertFrom-Json).$engine
```

## Optional five-task check

Stop chat first. Run this in the build shell after the verification
block. [The replay](../experiments/trellis_hip/qwen4_mtp_replay.py)
pins `--max-context 1024 --prefill 256` for comparison with the historical
plain greedy IDs. It checks each file and all five responses. The loop
includes calibrated MTP when the bank is present. Add `'q2'` to
`$modes` to check the embedded MTP path as well.
Choose a fresh output directory for each replay.

```powershell
$pack = if ($version -eq '2.25') { 'uniform' } else { 'd275' }
$modes = @('plain','dflash2')
if (Test-Path -LiteralPath 'weights/mtp/cal.bin') { $modes += 'cal' }
foreach ($test in $modes) {
    $extra = @()
    if ($test -eq 'cal') {
        $extra = @('--bank', (Resolve-Path 'weights/mtp/cal.bin' -ErrorAction Stop).Path)
    }
    & $python -EBs experiments/trellis_hip/qwen4_mtp_replay.py --pack $pack --engine $engine --engine-sha256 $engineHash --model $model --rebuilt --mode $test @extra --out "$test-$pack-01"
    if ($LASTEXITCODE) { throw "Replay failed for $test" }
}
```

[Per-request timings, draft counts and token hashes](../results/qwen4-caldera/shared-verify.json)
cover two runs per engine in A-B-B-A order and an additional B-A-A-B
check for 2.75 DFlash2. A is the [resident reader](https://github.com/casanovaalonso/caldera/tree/44eaaf034919fb7fe592de62afea86c969d4f1e2)
and B is the [shared verifier](https://github.com/casanovaalonso/caldera/tree/9e96993a71435873b9560f974cb3a2f945b13ca4).
Use a separate checkout and build tree for each revision. The historical table
reports B on an RX 9070 XT, Windows, HIP 7.2.1, greedy, FP16 KV,
context 1,024 and all 10,240 expert slots populated. Streaming counts
visible tokens after the first over the interval from first token to
completion. The fixed-length test uses engine decode time. Both exclude
prefill. See the [per-run comparison](https://github.com/casanovaalonso/caldera/blob/dadebf8f428ba0d88175a63fa46690981017ae3a/docs/model-file/trellis-h64-verify.md#verifier-measurements-on-rx-9070-xt)
for the 2.75 variability and the [earlier MTP study](../experiments/trellis_hip/QWEN_MTP.md)
for calibration and held-out results.
