# Pawnstorm benchmark script: perft suite + search bench, appends to benchmark history.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    cargo run --release -- bench
    cargo run --release -- bench search
}
finally {
    Pop-Location
}
