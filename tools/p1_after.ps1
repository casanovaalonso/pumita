# Queue the full P1 layer-5 check behind the existing scaling job, without editing it.
param([Parameter(Mandatory=$true)][string]$Workspace)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Workspace).Path
$worktree=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$statePath=Join-Path $root 'build/long-run-v2/status.json'
$py=Join-Path $root '.venv-agent/Scripts/python.exe'
$out=Join-Path $worktree 'build/p1-layer5.json'
if (Test-Path -LiteralPath $out) { throw 'P1 result already exists' }
$state=Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
if ($state.stage -ne 'completed' -and $state.stage -ne 'failed') {
    $runner=Get-Process -Id $state.pid -ErrorAction SilentlyContinue
    if ($runner) { $runner.WaitForExit() }
}
$state=Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
if ($state.stage -ne 'completed') { throw 'Scaling stopped without completion. GPU validation deferred.' }
Set-Location -LiteralPath $worktree
& $py -B -u -X utf8 tools/p1_quick.py --workspace $root --factor 4 --full --gpu --output $out
exit $LASTEXITCODE
