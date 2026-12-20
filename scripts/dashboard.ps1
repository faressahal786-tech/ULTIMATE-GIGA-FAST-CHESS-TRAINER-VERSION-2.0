# Pawnstorm dashboard: serves the live training dashboard for a run directory.
param(
    [string]$RunDir = "runs/default",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location "$root\trainer"
try {
    python -m pawnstorm_trainer.dashboard_server --run-dir $RunDir --port $Port
}
finally {
    Pop-Location
}
