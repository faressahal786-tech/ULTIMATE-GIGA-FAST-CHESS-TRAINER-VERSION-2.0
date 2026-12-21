# Pawnstorm benchmark script: build release, measure, append to benchmark history
# and print the delta against the previous entry.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $pyArgs = @("benchmarks/run_bench.py")
    if (Test-Path "data/random.psw") {
        $pyArgs += @("--weights", "data/random.psw", "--selfplay-games", "4")
    }
    $pyArgs += "--compare"

    python @pyArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}
