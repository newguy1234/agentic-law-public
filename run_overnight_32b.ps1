param(
    [switch]$Preflight,
    [int]$Limit = 8,
    [int]$NumBatch = 256,
    [ValidateSet('baseline', 'grounding')]
    [string]$Prompt = 'baseline'
)
$ErrorActionPreference = 'Stop'
$candidates = @(
    (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
    (Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe')
)
$runtime = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $runtime) {
    $runtime = Get-Command python -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch 'WindowsApps' } |
        Select-Object -First 1 -ExpandProperty Source
}
if (-not $runtime) { throw 'Install Python 3 or create .venv; the Windows Store alias is not a Python runtime.' }
$workerArgs = @((Join-Path $PSScriptRoot 'optimizer\replay_overnight.py'), '--limit', $Limit, '--num-batch', $NumBatch, '--prompt', $Prompt)
if ($Preflight) { $workerArgs += '--preflight' }
& $runtime @workerArgs
if ($LASTEXITCODE -ne 0) { throw "Overnight replay failed with exit code $LASTEXITCODE. Saved answers are retained." }
