# Pawnstorm trainer: runs the native C++ training loop.
param(
    [string]$RunDir = "runs/default",
    [int]$Generations = 1,
    [string]$Config = "",
    [switch]$Dashboard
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
    $trainerArgs = @("loop", "--run-dir", $RunDir, "--generations", "$Generations")
    if ($Config) { $trainerArgs += @("--config", $Config) }
    if ($Dashboard) { $trainerArgs += "--dashboard" }
    & $trainer @trainerArgs
}
finally {
    Pop-Location
}
