# Run in a fresh pwsh session. Requires only local Git, CPython 3.12 x64 and MSVC.
# This intentionally builds the CPU probes directly. The top-level CMake project
# requires Vulkan, glslc and spirv-val even when building only CPU targets.
#requires -Version 7.4
param([string] $Python = 'python')
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = Split-Path -Parent $PSScriptRoot
if ($env:GITHUB_ACTIONS -eq 'true') {
    if (-not $env:RUNNER_TOOL_CACHE) { throw 'RUNNER_TOOL_CACHE is not set' }
    $cache = Join-Path $env:RUNNER_TOOL_CACHE 'Python'
    $pythonExe = Get-ChildItem -LiteralPath $cache -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^3\.12\.\d+$' } |
        Sort-Object { [version]$_.Name } -Descending |
        ForEach-Object { Join-Path $_.FullName 'x64/python.exe' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
        Select-Object -First 1
    if (-not $pythonExe) { throw 'CPython 3.12 x64 missing from RUNNER_TOOL_CACHE' }
}
else {
    $pythonExe = (Get-Command $Python -CommandType Application).Source
}
& $pythonExe -B -S -c 'import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32 or sys.platform != "win32")'
& $pythonExe -B -S (Join-Path $root 'tests/test_ci_cpu.py')

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 tools not found' }
Import-Module (Join-Path $vs 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$compiler = (Get-Command cl.exe -CommandType Application).Source
Write-Host "Compiler $compiler"
$flags = @('/nologo', '/std:c++20', '/MD', '/EHsc', '/W4', '/WX', '/utf-8', '/fp:precise',
           '/permissive-', "/I$root/include", "/I$root/src")
$temp = [System.IO.Directory]::CreateTempSubdirectory('quant-cpu-')
Push-Location -LiteralPath $temp.FullName
try {
    & $compiler @flags /LD /Dquant_amd_EXPORTS "$root/src/quant/context.cpp" "$root/src/quant/codec.cpp" /Fe:quant_amd.dll
    & $compiler @flags "$root/tests/quant_codec.cpp" quant_amd.lib
    & ./quant_codec.exe roundtrip
    & ./quant_codec.exe invalid
    & $compiler @flags "$root/tests/gguf_digest.cpp" bcrypt.lib
    & ./gguf_digest.exe
    & $compiler @flags "$root/tests/gguf_staging.cpp"
    & ./gguf_staging.exe
}
finally {
    Pop-Location
    # Delete only this run's flat compiler outputs. Leave unexpected directories intact.
    $actual = (Resolve-Path -LiteralPath $temp.FullName).Path
    if ($actual -ne $temp.FullName -or $temp.LinkTarget -or
        $temp.Parent.FullName -ne [System.IO.Path]::TrimEndingDirectorySeparator([System.IO.Path]::GetTempPath())) {
        throw 'Unexpected scratch directory'
    }
    foreach ($item in $temp.GetFiles()) {
        if ($item.Extension -in '.dll','.exe','.obj','.lib','.exp') { $item.Delete() }
    }
    $temp.Delete()
}
