[CmdletBinding()]
param(
    [string]$Prompt = 'The capital of France is',
    [ValidateRange(1,1024)][int]$Tokens = 32,
    [ValidateRange(256,4096)][int]$CacheMiB = 4096,
    [string]$Model = "$PSScriptRoot/../build/Nano-Trellis2-MXFP4.gguf",
    [string]$Device = 'Vulkan0'
)
$ErrorActionPreference = 'Stop'
$exe = "$PSScriptRoot/../build/amd-fork/bin/llama-completion.exe"
if (!(Test-Path -LiteralPath $exe)) { throw "Missing $exe" }
if (!(Test-Path -LiteralPath $Model)) { throw "Missing $Model" }
$options = @(
    '-m', $Model, '--device', $Device, '-ngl', 'all', '--fit', 'off',
    '--load-mode', 'mmap', '--cpu-moe', '--moe-cache-mib', $CacheMiB,
    '--moe-cache-cpu-share', '0', '-c', '2048', '-b', '32', '-ub', '1',
    '--no-warmup', '--no-conversation', '--simple-io', '--temp', '0',
    '-t', '6', '-n', $Tokens, '-p', $Prompt
)
& $exe @options
if ($LASTEXITCODE -ne 0) { throw "llama-completion exited with $LASTEXITCODE" }
