#Requires -Version 7.4
# The local patched llama-perplexity and WikiText-2 raw
# archive are staged in build/wiki. Use -Chunks for an explicit prefix only.
param(
    [ValidateSet('both','source','candidate')][string]$Model = 'both',
    [ValidateScript({ $_ -eq -1 -or $_ -gt 0 })][int]$Chunks = -1,
    [ValidateRange(1,256)][int]$Threads = 6,
    [string]$SourcePath = "$HOME/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf",
    [string]$CandidatePath = "$PSScriptRoot/../build/Qwen4-35B-A3B-Q4KM-Trellis2.gguf",
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$dir = Join-Path $root 'build/wiki'
$exe = Join-Path $dir 'llama-perplexity.exe'
$test = Join-Path $dir 'wikitext-2-raw/wiki.test.raw'
if ((Get-FileHash $test).Hash -ne '173C87A53759E0201F33E0CCF978E510C2042D7F2CB78229D9A50D79B9E7DD08') {
    throw 'Unexpected WikiText-2 test file'
}
$models = [ordered]@{ source = $SourcePath; candidate = $CandidatePath }
$environment = @{ GGML_VK_DISABLE_COOPMAT_MAINTENANCE1 = '1' }
$stamp = Get-Date -Format yyyyMMdd-HHmmss-fff
foreach ($key in $models.Keys) {
    if ($Model -ne 'both' -and $Model -ne $key) { continue }
    $path = (Get-Item -LiteralPath $models[$key]).FullName
    $prefix = "$dir/$stamp-$key"
    $arguments = "-m `"$path`" -f `"$test`" --device Vulkan0 --gpu-layers 99 --cpu-moe --fit off --moe-cache-mib 2048 --moe-cache-cpu-share 0 --no-warmup --load-mode mmap -np 1 -c 512 -b 512 -ub 128 -t $Threads -tb $Threads"
    if ($Chunks -gt 0) { $arguments += " --chunks $Chunks" }
    Write-Host "$exe $arguments"
    if ($DryRun) { continue }
    Write-Host "Progress log $prefix.err"
    $process = Start-Process -FilePath $exe -ArgumentList $arguments -Environment $environment -WindowStyle Hidden -Wait -PassThru -RedirectStandardError "$prefix.err" -RedirectStandardOutput "$prefix.out"
    $log = (Get-Content "$prefix.err" -Raw) + (Get-Content "$prefix.out" -Raw)
    if ($process.ExitCode -ne 0 -or $log -notmatch 'calculating perplexity over (\d+) chunks, n_ctx=512') {
        throw "Failed to verify run. See $prefix.err"
    }
    $actual = [int]$Matches[1]
    if ($log -notmatch 'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)') {
        throw "Missing finite PPL. See $prefix.err"
    }
    $result = [ordered]@{ model=$key; environment=$environment; arguments=$arguments; chunks=$actual; scored_tokens=255*$actual; ppl=[double]$Matches[1]; stderr=[double]$Matches[2] }
    $result | ConvertTo-Json | Tee-Object -FilePath "$prefix.json"
}
