# Run Pumita with DFlash2 or calibrated MTP on Windows

Choose one row. **DFlash2 and plain generation** need only the complete
model. **Calibrated MTP** needs both files in the chosen row.
[Compare quality, first-token latency and decoding](qwen4-results.md).

The first is a complete
model with the draft layer rebuilt from the official Qwen checkpoint.
The second supplies its calibrated H64 draft experts. You can skip the
original model download, BF16 shards, conversion and calibration.

| Pack | Complete model | Draft experts | Calibrated MTP, five tasks |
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
For the 2.25 prefill optimization, set `$exactPrefill = $true` there.
For 2.75, set `$d275Prefill = $true`. You can enable both in one build.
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

| Pumita | Plain | Calibrated MTP | DFlash2 | DFlash2, 512 new tokens |
| --- | ---: | ---: | ---: | ---: |
| 2.25 | 121.03 | 243.28 | **292.11** | 235.50 |
| 2.75 | 116.16 | **241.31** | 227.55 | 206.99 |

The first three columns are five-task streaming tokens/s. The last is
engine decode tokens/s on four separate 128-token inputs. The short
test used the same rebuilt file in every mode. Start with `dflash2`
for code. On 2.75 it had the [lowest total time on 164 tasks](qwen4-d275.md#short-prompts)
including prefill. Try `plain` for brief replies or `cal` to reproduce
the five-task MTP configuration. Only `cal` reads the bank.

## Verify and start chat

Install the server dependencies once. Read the Radeon device number in
the output of `hipInfo.exe`, especially on PCs with an integrated GPU.

```powershell
& $python -m pip install -r "$c/requirements.txt"
if ($LASTEXITCODE) { throw 'Server dependency installation failed' }
Remove-Item Env:HIP_VISIBLE_DEVICES,Env:ROCR_VISIBLE_DEVICES,Env:CUDA_VISIBLE_DEVICES,Env:GPU_DEVICE_ORDINAL -ErrorAction SilentlyContinue
& "$env:HIP_PATH/bin/hipInfo.exe"
```

For 2.75 on a single RX 9070 XT, the [supervised launcher](qwen4-d275.md#launch)
adds memory checks and an optional 64K profile. The manual short launch
below runs without the supervisor. Use the [paired reader](qwen4-release.md)
for strict placement on either pack. On a load failure check free memory
and the engine log. Removing `@strict` restores automatic cache sizing
and allows CPU fallback, which changed some answers in testing.

Set `$physical` below to that device number. Checking the model hash
reads the entire file. The bank override applies only to this launch.
Stop the server with Ctrl+C before changing models.

```powershell
$physical = '0'
$mode = 'dflash2'  # Or 'plain' or 'cal'
$mapping = @()
$strict = @('--require-full-experts','--expert-cache','auto','--adapt-every','0','--adapt-swaps','0')
if ($version -eq '2.75') { $mapping += '--mmap-experts' }
$hashes = @{
    '2.25' = '496135d9dde2ac065ca28f6be433a767fc6721ef8f6fde02d54b2e993a9e7bbf'
    '2.75' = '824b1df765aba14693e58b6e9163131bf7d93abdc9f2751703ec167aa69b18db'
}
$model = (Resolve-Path -LiteralPath "weights/mtp/Pumita-$version-official-MTP.basalt" -ErrorAction Stop).Path
$experts = Join-Path $c 'data/profiles/qwen4exp-40x256.prof'
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hashes[$version]) { throw 'Wrong MTP model' }
$bank = $null
switch ($mode) {
    'cal' {
        $bank = (Resolve-Path -LiteralPath 'weights/mtp/cal.bin' -ErrorAction Stop).Path
        if ((Get-FileHash -LiteralPath $bank -Algorithm SHA256 -ErrorAction Stop).Hash -ne 'e856dc9859e2451f9de97774ed0f602357e7feac27e2094c5094b992d2345e7e') { throw 'Wrong MTP bank' }
        $draft = @('--spec','4','--drafter','mtp','--mtp-max-t','4')
    }
    'dflash2' { $draft = @('--spec','8','--drafter','dflash2') }
    'plain' { $draft = @('--spec','0') }
    default { throw 'Choose cal, dflash2 or plain' }
}
$env:HIP_VISIBLE_DEVICES = $physical
$previousBank = $env:BASALT_QWEN4_MTP_BANK
try {
    $env:BASALT_QWEN4_MTP_BANK = $bank
    & $engine serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill 256 --prompt-cache 0 @draft @mapping @strict --suffix-draft 0 --ple-io direct --alias qwen4
    if ($LASTEXITCODE) { throw 'Server stopped with an error' }
} finally {
    $env:BASALT_QWEN4_MTP_BANK = $previousBank
}
```

Wait for `weights  loaded` and open [local chat](http://127.0.0.1:8080/).
The server prints an **engine log** path. After loading, verify that it says
`10240/10240 unique expert slots populated on GPU 0`. For `cal`, also look for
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
block. The loop checks each file and compares the five responses to
the saved plain greedy IDs. The loop includes calibrated MTP when the bank is present.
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
Use a separate checkout and build tree for each revision. The table
reports B on an RX 9070 XT, Windows, HIP 7.2.1, greedy, FP16 KV,
context 1,024 and all 10,240 expert slots populated. Streaming counts
visible tokens after the first over the interval from first token to
completion. The fixed-length test uses engine decode time. Both exclude
prefill. See the [per-run comparison](https://github.com/casanovaalonso/caldera/blob/dadebf8f428ba0d88175a63fa46690981017ae3a/docs/model-file/trellis-h64-verify.md#verifier-measurements-on-rx-9070-xt)
for the 2.75 variability and the [earlier MTP study](../experiments/trellis_hip/QWEN_MTP.md)
for calibration and held-out results.
