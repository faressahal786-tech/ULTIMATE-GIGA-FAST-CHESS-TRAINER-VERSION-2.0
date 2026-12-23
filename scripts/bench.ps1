# Pawnstorm benchmark script: perft suite + search bench, appends to benchmark history.
param([switch]$Quick, [switch]$NoBuild)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not $NoBuild) { cargo build --release }
    $args = @{}
    if ($Quick) { $args.Quick = $true }
    if (Test-Path "data\random.psw") { $args.Weights = "data\random.psw" }
    $args.SelfplayGames = 4
    $args.Compare = $true
    & (Join-Path $root "benchmarks\run_bench.ps1") @args
}
finally {
    Pop-Location
}
