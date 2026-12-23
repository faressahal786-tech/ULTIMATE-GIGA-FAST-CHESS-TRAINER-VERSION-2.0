# Pawnstorm dashboard: serves the live training dashboard for a run directory
# using the native C++ trainer.
param(
    [string]$RunDir = "runs/default",
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$trainer = Join-Path $root "trainer-cpp\build\ps-trainer.exe"
if (-not (Test-Path $trainer)) {
    Push-Location (Join-Path $root "trainer-cpp")
    try { powershell -ExecutionPolicy Bypass -File build.ps1 } finally { Pop-Location }
}
Push-Location $root
try {
    & $trainer dashboard --run-dir $RunDir --port $Port
}
finally {
    Pop-Location
}
