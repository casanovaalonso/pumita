#requires -Version 7.3
<#
.SYNOPSIS
Build and verify a local-only core trial from a fresh CMake core install.
.DESCRIPTION
Supply trusted build tools and the compiler's x64 Microsoft.VC145.CRT
directory. Python and DUMPBIN are build-time dependencies only. No package
binary is executed. This command has no publishing mode.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [Parameter(Mandatory)][string]$Redist,
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$Dumpbin
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandArgumentPassing = 'Standard'
$interpreter = (Get-Item -LiteralPath $Python).FullName
$final = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
$final = [System.IO.Path]::TrimEndingDirectorySeparator($final)
if (Test-Path -LiteralPath $final) { throw 'Output directory must be new' }
$temporary = $final + '.' + [Guid]::NewGuid().ToString('N') + '.partial'
$worker = Join-Path $PSScriptRoot 'package_core.py'
$parameters = @('--root', $Root, '--redist', $Redist, '--staging', $temporary)
if ($Dumpbin) { $parameters += @('--dumpbin', (Get-Item -LiteralPath $Dumpbin).FullName) }

$report = & $interpreter -I -B -X utf8 $worker @parameters
if ($LASTEXITCODE -ne 0) { throw "Local core package failed with exit code $LASTEXITCODE" }
# Move only a fully verified trial. Never replace a racing destination or
# recursively remove a failed staging tree that another process might own.
if (-not [System.IO.File]::Exists([System.IO.Path]::Combine($temporary, 'inventory.json'))) {
    throw 'Missing verified inventory'
}
[System.IO.Directory]::Move($temporary, $final)
$report
