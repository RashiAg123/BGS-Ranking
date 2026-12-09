$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $project '.venv\Scripts\python.exe'
$trustedSklearn = Join-Path $env:LOCALAPPDATA 'BGS-Ranking-runtime'

if (-not (Test-Path -LiteralPath $python)) {
    throw "Project virtual environment not found: $python"
}
if (Test-Path -LiteralPath (Join-Path $trustedSklearn 'sklearn')) {
    $env:PYTHONPATH = $trustedSklearn
}

Set-Location -LiteralPath $project
& $python -u -m bgs.main_experiment --instances 500 --batch-size 32 --seed 42
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
