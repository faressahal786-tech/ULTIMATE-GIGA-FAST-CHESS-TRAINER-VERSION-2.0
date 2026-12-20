# Pawnstorm trainer: launches the self-play training orchestrator and dashboard.
param(
    [string]$Config = "configs/default.json"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location "$root\trainer"
try {
    python -m pawnstorm_trainer.orchestrator --config $Config
}
finally {
    Pop-Location
}
