# Pawnstorm build script: compiles the engine in release mode.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    cargo build --release
    Write-Host "Built $root\target\release\pawnstorm.exe"
}
finally {
    Pop-Location
}
