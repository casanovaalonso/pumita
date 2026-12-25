#requires -Version 7.3
<#
.SYNOPSIS
Build the opt-in Pumita HIP encoders and optionally package the Caldera reader.
.DESCRIPTION
Run native builds in an x64 Visual Studio developer shell. CheckOnly validates
configuration without compiling, loading a HIP runtime, or executing a GPU test.
No sources are downloaded and no files are published.
#>
[CmdletBinding()]
param(
    [string]$Sdk = $env:HIP_PATH,
    [string]$Out,
    [string]$Python = 'python.exe',
    [string]$CMake = 'cmake.exe',
    [string]$Caldera,
    [ValidatePattern('^v[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$')]
    [string]$Tag = 'v0.7.3',
    [ValidateRange(1, 128)][int]$Jobs = 3,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandArgumentPassing = 'Standard'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $repo 'build' }
$destination = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
$encoders = Join-Path $destination 'encoders'
$recipes = Join-Path $repo 'experiments/trellis_hip'
$table = Join-Path $repo 'formats/trellis-h64-v1/levels.f32le'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code $LASTEXITCODE"
    }
}

function Resolve-Tool {
    param([string]$Name)
    $command = Get-Command -Name $Name -CommandType Application -ErrorAction Stop
    return $command.Source
}

if (-not $Sdk) { throw 'Pass -Sdk <HIP 7.2.1 development SDK> or set HIP_PATH.' }
$sdkRoot = (Get-Item -LiteralPath $Sdk -ErrorAction Stop).FullName
$interpreter = Resolve-Tool $Python
$cmakeTool = Resolve-Tool $CMake
Invoke-Checked $interpreter @('-I', '-B', '-c',
    'import struct,sys; assert sys.version_info[:2] == (3,12) and struct.calcsize("P") == 8, "CPython 3.12 x64 is required"')
$cmakeVersion = & $cmakeTool --version
if ($LASTEXITCODE -ne 0 -or $cmakeVersion[0] -notmatch 'cmake version (\d+)\.(\d+)') {
    throw 'Cannot determine CMake version.'
}
if ([int]$Matches[1] -lt 3 -or ([int]$Matches[1] -eq 3 -and [int]$Matches[2] -lt 24)) {
    throw 'CMake 3.24 or newer is required.'
}
foreach ($relative in @('include/hip/hip_version.h', 'bin/amdhip64_7.dll',
                        'lib/amdhip64.lib', 'lib/llvm/bin/clang++.exe',
                        'lib/llvm/amdgcn/bitcode')) {
    if (-not (Test-Path -LiteralPath (Join-Path $sdkRoot $relative))) {
        throw "Incomplete HIP 7.2.1 development SDK: missing $relative"
    }
}
if (-not (Test-Path -LiteralPath $table -PathType Leaf) -or
    (Get-Item -LiteralPath $table).Length -ne 16384 -or
    (Get-FileHash -LiteralPath $table -Algorithm SHA256).Hash.ToLowerInvariant() -ne
        'ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f') {
    throw 'The tracked H64 level table is missing or has an unexpected SHA-256.'
}

$calderaRoot = $null
if ($Caldera) {
    $calderaRoot = (Get-Item -LiteralPath $Caldera -ErrorAction Stop).FullName
    foreach ($relative in @('CMakeLists.txt', 'cmake/trellis_h64_mode.cmake', 'tools/package_release.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $calderaRoot $relative) -PathType Leaf)) {
            throw "Expected a Caldera H64 source checkout: missing $relative"
        }
    }
    $calderaCMake = Get-Content -LiteralPath (Join-Path $calderaRoot 'CMakeLists.txt') -Raw
    if ($calderaCMake -notmatch 'project\(basalt VERSION ([^\s)]+)' -or
        ($Tag.Substring(1).Split('-')[0] -ne $Matches[1])) {
        throw 'Tag must match the version in the Caldera CMakeLists.txt.'
    }
    foreach ($relative in @('lib/llvm/bin/clang.exe', 'bin/libhipblaslt.dll',
                            'bin/amd_comgr0702.dll', 'lib/cmake/hip/hip-config.cmake',
                            'lib/cmake/hipblaslt/hipblaslt-config.cmake')) {
        if (-not (Test-Path -LiteralPath (Join-Path $sdkRoot $relative))) {
            throw "Incomplete Caldera development SDK: missing $relative"
        }
    }
}

if (-not $CheckOnly) {
    if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
        throw 'Run this build in an x64 Visual Studio developer shell (VSCMD_ARG_TGT_ARCH=x64).'
    }
    foreach ($tool in @('cl.exe', 'dumpbin.exe', 'ninja.exe')) { $null = Resolve-Tool $tool }
}

# Restore the caller's environment even if configuration or compilation fails.
$environmentNames = @('PATH', 'HIP_PATH', 'ROCM_PATH', 'HIP_PLATFORM', 'CFLAGS', 'CXXFLAGS',
    'CPPFLAGS', 'LDFLAGS', 'CL', '_CL_', 'LINK', '_LINK_', 'CMAKE_TOOLCHAIN_FILE')
$previous = @{}
foreach ($name in $environmentNames) { $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
    $env:HIP_PATH = $sdkRoot
    $env:ROCM_PATH = $sdkRoot
    $env:HIP_PLATFORM = 'amd'
    $env:PATH = @((Split-Path -Parent $cmakeTool), (Join-Path $sdkRoot 'bin'),
        (Join-Path $sdkRoot 'lib/llvm/bin'), $previous['PATH']) -join [IO.Path]::PathSeparator
    foreach ($name in $environmentNames | Where-Object { $_ -notin @('PATH', 'HIP_PATH', 'ROCM_PATH', 'HIP_PLATFORM') }) {
        [Environment]::SetEnvironmentVariable($name, $null, 'Process')
    }
    $mode = if ($CheckOnly) { 'ON' } else { 'OFF' }
    foreach ($recipe in @('build_qwen_h64.cmake', 'build_qwen_mixed_probe.cmake')) {
        Invoke-Checked $cmakeTool @("-DOUT=$encoders", "-DCHECK_ONLY=$mode", '-P', (Join-Path $recipes $recipe))
    }
    if ($CheckOnly) {
        Write-Host 'Pumita CPU-only configuration checks passed; no compilation or HIP runtime load.'
        return
    }
    Copy-Item -LiteralPath $table -Destination (Join-Path $encoders 'levels.f32le') -Force
    if ($calderaRoot) {
        $calderaBuild = Join-Path $destination 'caldera-build'
        Invoke-Checked $interpreter @('-B', (Join-Path $recipes 'build_qwen_caldera.py'),
            '--sdk', $sdkRoot, '--caldera', $calderaRoot, '--out', $calderaBuild, '--jobs', "$Jobs")
        Invoke-Checked $cmakeTool @('--build', $calderaBuild, '--target', 'basalt-device', '-j', "$Jobs")
        Invoke-Checked $interpreter @('-I', '-B', (Join-Path $calderaRoot 'tools/package_release.py'),
            '--tag', $Tag, '--platform', 'windows-x64', '--profile', 'h64', '--root', $calderaRoot,
            '--out', (Join-Path $destination 'dist'))
    }
    $files = @{}
    foreach ($name in @('trellis_tiled.dll', 'qwen_mixed_probe.dll', 'levels.f32le')) {
        $files[$name] = (Get-FileHash -LiteralPath (Join-Path $encoders $name) -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $report = [ordered]@{
        schema = 'pumita-native-build-v1'; hip_sdk = $sdkRoot; arch = 'gfx1201'
        encoders = $encoders; files = $files; caldera = $calderaRoot
        recipe_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    }
    $report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $destination 'pumita-native.json') -Encoding utf8
    Write-Host "Pumita native encoders ready in $encoders"
} finally {
    foreach ($name in $environmentNames) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
