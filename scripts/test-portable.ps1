#requires -Version 5.1
<#
.SYNOPSIS
Verify a trusted local P05 ZIP and exercise the relocated core without Python.
.DESCRIPTION
Supply a separately recorded SHA-256 and a new path in a trusted directory.
-VerifyOnly checks the archive layout and extracts it without running code.
The default smoke test checks Vulkan discovery and rejection of invalid input.
It does not certify a clean host or the complete conversion.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$Sha256,
    [Parameter(Mandatory)][string]$OutDir,
    [switch]$VerifyOnly
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Invoke-PortableProbe([string]$Exe, [string]$Work, [string]$Arguments, [int]$Expected) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.WorkingDirectory = $Work
    $info.Arguments = $Arguments
    $info.CreateNoWindow = $true
    $info.UseShellExecute = $false
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.EnvironmentVariables.Clear()
    foreach ($key in 'SystemRoot','WINDIR','TEMP','TMP','LOCALAPPDATA','APPDATA','USERPROFILE','ProgramData') {
        $value = [Environment]::GetEnvironmentVariable($key)
        if ($value) { $info.EnvironmentVariables[$key] = $value }
    }
    $info.EnvironmentVariables['PATH'] = [Environment]::SystemDirectory
    $process = [Diagnostics.Process]::Start($info)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(30000)) {
            $process.Kill()
            throw 'portable: probe timeout'
        }
        if (-not $stdout.Wait(5000) -or -not $stderr.Wait(5000)) { throw 'portable: stream timeout' }
        if ($process.ExitCode -ne $Expected) {
            throw "portable: exit $($process.ExitCode) $($stderr.Result)"
        }
        return @{ output = $stdout.Result; error = $stderr.Result }
    } finally { $process.Dispose() }
}

$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
if (Test-Path -LiteralPath $target) { throw 'portable: existing destination' }
$file = [IO.File]::OpenRead((Get-Item -LiteralPath $Archive).FullName)
try {
    if ($file.Length -gt 50MB) { throw 'portable: archive exceeds size limit' }
    $hasher = [Security.Cryptography.SHA256]::Create()
    try { $actual = [BitConverter]::ToString($hasher.ComputeHash($file)).Replace('-', '') }
    finally { $hasher.Dispose() }
    if ($actual -ne $Sha256) {
        throw 'portable: ZIP size or SHA-256 mismatch'
    }
    $file.Position = 0
    $zip = [IO.Compression.ZipArchive]::new($file, [IO.Compression.ZipArchiveMode]::Read)
    try {
        # Exact Windows x64 VC145 profile covered by this probe.
        $missing = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
        foreach ($name in 'quant-amd.exe','ggml-base.dll','msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll') {
            $null = $missing.Add("bin/$name")
        }
        $fileCount = $missing.Count
        [long]$bytes = 0
        foreach ($entry in $zip.Entries) {
            $name = $entry.FullName
            if (-not $missing.Remove($name)) {
                throw 'portable: unexpected or duplicate entry'
            }
            $bytes += $entry.Length
            if ($entry.Length -le 0 -or $bytes -gt 150MB) { throw 'portable: invalid installed size' }
        }
        if ($missing.Count) { throw 'portable: incomplete VC145 profile' }
        $null = New-Item -ItemType Directory -Path $target
        $null = [IO.Directory]::CreateDirectory((Join-Path $target 'bin'))
        foreach ($entry in $zip.Entries) {
            $dest = Join-Path $target $entry.FullName
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $false)
            if ((Get-Item -LiteralPath $dest).Length -ne $entry.Length) { throw 'portable: incomplete file' }
        }
    } finally { $zip.Dispose() }
} finally { $file.Dispose() }

$result = [ordered]@{ archive_sha256 = $Sha256.ToLowerInvariant(); installed_bytes = $bytes
    files = $fileCount; native_probes = $false; certified = $false }
if (-not $VerifyOnly) {
    $exe = Join-Path $target 'bin/quant-amd.exe'
    $work = Join-Path (Split-Path -Parent $target) ("probe-" + [Guid]::NewGuid().ToString("N"))
    $null = New-Item -ItemType Directory -Path $work
    $doctor = Invoke-PortableProbe $exe $work 'doctor --json' 0
    $devices = @(($doctor.output | ConvertFrom-Json).devices | Where-Object { $_.streaming -eq $true })
    if ($devices.Count -eq 0) { throw 'portable: no suitable streaming adapter' }
    [IO.File]::WriteAllText((Join-Path $work 'invalid.gguf'), 'GGUF')
    $bad = Invoke-PortableProbe $exe $work 'convert --input invalid.gguf --profile qwen3-8b-base --out invalid' 1
    if ($bad.error -notmatch 'expected the pinned Qwen3-8B BF16 GGUF' -or
        (Test-Path -LiteralPath (Join-Path $work 'invalid'))) { throw 'portable: invalid rejection' }
    $result.native_probes = $true
    $result.adapters = @($devices | Select-Object name, uuid, driver)
}
$result | ConvertTo-Json -Depth 4
