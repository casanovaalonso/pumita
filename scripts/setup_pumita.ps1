#requires -Version 7.3
# Run from an extracted Windows kit. The SDK and model are separate from the kit.
[CmdletBinding()]
param(
    [string]$Sdk = $env:HIP_PATH,
    [ValidateSet('2.25', '2.75')][string]$Pack,
    [string]$Model,
    [string]$Python,
    [string]$Wheelhouse
)
$ErrorActionPreference = 'Stop'
if ($Python) {
    & $Python -I -c 'import struct,sys; sys.exit(0 if sys.version_info[:2] == (3,12) and struct.calcsize("P")==8 else 1)'
    if ($LASTEXITCODE) { throw 'Use CPython 3.12 x64.' }
}
if (-not $Sdk) { throw 'Set -Sdk to the ROCm 7.2.1 development root.' }
if ($Model -and -not $Pack) { throw 'Use -Pack with -Model.' }
if ($Wheelhouse -and $Pack -and -not $Model) { throw 'Offline setup requires -Model when selecting a pack.' }
$sdkRoot = (Get-Item -LiteralPath $Sdk).FullName
if (-not (Test-Path -LiteralPath (Join-Path $sdkRoot 'bin/amdhip64_7.dll'))) { throw 'Invalid HIP SDK' }
foreach ($line in Get-Content -LiteralPath (Join-Path $PSScriptRoot 'SHA256SUMS')) {
    if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { throw 'Malformed checksum record' }
    $path = Join-Path $PSScriptRoot $Matches[2]
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $Matches[1]) { throw "Corrupt file at $path" }
}
$venv = Join-Path $PSScriptRoot '.venv'
$exe = Join-Path $venv 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $exe)) {
    if ($Python) { & $Python -I -m venv $venv }
    else { & py -3.12 -m venv $venv }
    if ($LASTEXITCODE) { throw 'Creating the Python 3.12 environment failed' }
}
$wheel = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter 'pumita-*.whl')
if ($wheel.Count -ne 1) { throw 'Expected one Pumita wheel' }
$install = @('-I','-m','pip','install','--only-binary=:all:','--disable-pip-version-check')
if ($Wheelhouse) { $install += @('--no-index', '--find-links', (Get-Item -LiteralPath $Wheelhouse).FullName) }
$lock = if ($Pack) { 'pumita-chat-win.lock' } else { 'h64-cpu-win.lock' }
& $exe @install --require-hashes -r (Join-Path $PSScriptRoot $lock)
if ($LASTEXITCODE) { throw 'Installing verified Python dependencies failed' }
& $exe -I -m pip install --no-deps --force-reinstall --no-index $wheel[0].FullName
if ($LASTEXITCODE) { throw 'Installing the Pumita wheel and dependencies failed' }
$cli = Join-Path $venv 'Scripts/pumita.exe'
$env:HIP_PATH = $sdkRoot
if ($Pack) {
    $select = @('install', $Pack, '--sdk', $sdkRoot, '--caldera', (Join-Path $PSScriptRoot 'caldera'))
    if ($Model) { $select += @('--file', (Get-Item -LiteralPath $Model).FullName) }
    & $cli @select
    if ($LASTEXITCODE) { throw 'Pack installation failed' }
}
& $cli doctor
if ($LASTEXITCODE) { throw 'Hardware or runtime validation failed' }
