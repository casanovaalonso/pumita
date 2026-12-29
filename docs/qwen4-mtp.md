# Run Pumita with calibrated MTP on Windows

Choose one row and download **both files**. The first is a complete
model with the draft layer rebuilt from the official Qwen checkpoint.
The second supplies its calibrated H64 draft experts. You can skip the
original model download, BF16 shards, conversion and calibration.

| Pack | Complete model | Draft experts | Five-task stream rate |
| --- | --- | --- | ---: |
| 2.25 | [Pumita-2.25-official-MTP.basalt](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/resolve/5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0/mtp/Pumita-2.25-official-MTP.basalt) · 25.32 GB | [cal.bin](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/resolve/5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0/mtp/cal.bin) · 216 MiB | 195.23 tok/s |
| 2.75 | [Pumita-2.75-official-MTP.basalt](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/resolve/09ecdc699bf9fc3da37c81871ecc34e1f95c0733/mtp/Pumita-2.75-official-MTP.basalt) · 27.34 GB | [cal.bin](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/resolve/09ecdc699bf9fc3da37c81871ecc34e1f95c0733/mtp/cal.bin) · 216 MiB | 208.51 tok/s |

Both copies of `cal.bin` are identical. We calibrated the draft experts on
Pumita 2.25 and tested the bank with both targets. The two rebuilt
models have distinct weights and checksums. Pair the bank only with the
rebuilt models in this table. The original packs at the repository roots
remain available for the standard regression and CLI.

## Build the reader once

Use the [Windows prerequisites and build](qwen4-amd-windows.md#prepare-the-build)
through the end of **Prepare the build**, then return here before “Download one pack”.
Use the fork's H64 reader at [69506e7](https://github.com/casanovaalonso/caldera/tree/69506e79e69c520896ac351242717c1beb980337)
or a compatible later build. Keep the same PowerShell open at the Pumita
root. The commands below use the build's `$python`, `$engine`, `$engineHash`,
`$c` and `$env:HIP_PATH`. Close other model servers first.

## Download one pair

Choose `2.25` or `2.75`. The two explicit filenames keep the standard
pack out of this download. If you used the links instead, place both
files under `weights/mtp/`, set `$version` and skip the download commands.

```powershell
$version = '2.25'
$revisions = @{
    '2.25' = '5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0'
    '2.75' = '09ecdc699bf9fc3da37c81871ecc34e1f95c0733'
}
if (!$revisions.ContainsKey($version)) { throw 'Choose 2.25 or 2.75' }
& $python -m pip install huggingface_hub
if ($LASTEXITCODE) { throw 'Hugging Face CLI installation failed' }
$hf = (Resolve-Path .venv/Scripts/hf.exe -ErrorAction Stop).Path
& $hf download "casanovalonso/Qwen4-35B-A3B-Pumita-${version}bpw" "mtp/Pumita-$version-official-MTP.basalt" mtp/cal.bin --revision $revisions[$version] --local-dir ./weights
if ($LASTEXITCODE) { throw 'Download failed' }
```

## Verify and start chat

Install the server dependencies once. Read the Radeon device number in
the output of `hipInfo.exe`, especially on PCs with an integrated GPU.

```powershell
& $python -m pip install -r "$c/requirements.txt"
if ($LASTEXITCODE) { throw 'Server dependency installation failed' }
Remove-Item Env:HIP_VISIBLE_DEVICES -ErrorAction SilentlyContinue
& "$env:HIP_PATH/bin/hipInfo.exe"
```

Set `$physical` below to that device number. Checking the model hash
reads the entire file. The bank override applies only to this launch.
Stop the server with Ctrl+C before changing models.

```powershell
$physical = '0'
$hashes = @{
    '2.25' = '496135d9dde2ac065ca28f6be433a767fc6721ef8f6fde02d54b2e993a9e7bbf'
    '2.75' = '824b1df765aba14693e58b6e9163131bf7d93abdc9f2751703ec167aa69b18db'
}
$model = (Resolve-Path -LiteralPath "weights/mtp/Pumita-$version-official-MTP.basalt" -ErrorAction Stop).Path
$bank = (Resolve-Path -LiteralPath 'weights/mtp/cal.bin' -ErrorAction Stop).Path
$experts = Join-Path $c 'data/profiles/qwen4exp-40x256.prof'
if ((Get-FileHash -LiteralPath $model -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hashes[$version]) { throw 'Wrong MTP model' }
if ((Get-FileHash -LiteralPath $bank -Algorithm SHA256 -ErrorAction Stop).Hash -ne 'e856dc9859e2451f9de97774ed0f602357e7feac27e2094c5094b992d2345e7e') { throw 'Wrong MTP bank' }
$env:HIP_VISIBLE_DEVICES = $physical
$previousBank = $env:BASALT_QWEN4_MTP_BANK
try {
    $env:BASALT_QWEN4_MTP_BANK = $bank
    & $engine serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill 256 --prompt-cache 0 --spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0 --ple-io direct --alias qwen4
    if ($LASTEXITCODE) { throw 'Server stopped with an error' }
} finally {
    $env:BASALT_QWEN4_MTP_BANK = $previousBank
}
```

Wait for `weights  loaded` and open [local chat](http://127.0.0.1:8080/).
The server prints an **engine log** path. Look inside that file for
`external H64 expert bank, 884736 bytes per expert`. The rebuilt model
alone uses embedded Q2_0 draft experts. A successful response by itself
does not confirm that the calibrated bank loaded.

For an API check, use a second PowerShell window.

```powershell
$body = @{ model = 'qwen4'; messages = @(@{role='user'; content='Say hello in one short sentence.'}); max_tokens = 64; temperature = 0 } | ConvertTo-Json -Depth 6
(Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

## Restart without downloading again

In a new PowerShell at the Pumita root, run this block, then repeat the
[verification and launch block](#verify-and-start-chat) starting at
`$physical`. Keep both files in `weights/mtp/`.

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
block, with a fresh output directory. It verifies both files again,
selects the bank for its child process and checks all five responses
against the target's plain greedy IDs.

```powershell
$pack = if ($version -eq '2.25') { 'uniform' } else { 'd275' }
& $python -EBs experiments/trellis_hip/qwen4_mtp_replay.py --pack $pack --engine $engine --engine-sha256 $engineHash --model $model --rebuilt --mode cal --bank $bank --out "cal-$pack-01"
if ($LASTEXITCODE) { throw 'MTP replay failed' }
```

The rates above come from one local run per pack on an RX 9070 XT,
HIP 7.2.1, greedy decoding and context 1,024. Timing excludes prefill,
the first visible token and stop IDs. See the [full measurements](../experiments/trellis_hip/QWEN_MTP.md)
for acceptance, baseline comparisons and the mixed results on held-out prompts.
