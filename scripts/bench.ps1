# Pawnstorm benchmark script: build release, measure, append to benchmark history
# and print the delta against the previous entry.
#
#   scripts/bench.ps1                       full run (perft, search, NNUE, self-play)
#   scripts/bench.ps1 -Quick                one repeat per measurement (smoke check)
#   scripts/bench.ps1 -Profile              subsystem budget profile instead
#   scripts/bench.ps1 -NoBuild              use the existing release binary
#   scripts/bench.ps1 -- --repeat 5         extra args are passed to the python tool
param(
    [switch]$Quick,
    [switch]$Profile,
    [switch]$NoBuild,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (-not $NoBuild) {
        cargo build --release
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    if ($Profile) {
        $pyArgs = @("benchmarks/profile_hotspots.py")
        if ($Quick) { $pyArgs += "--quick" }
        $pyArgs += $ExtraArgs
        python @pyArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    else {
        $pyArgs = @("benchmarks/run_bench.py")
        if (Test-Path "data/random.psw") {
            $pyArgs += @("--weights", "data/random.psw", "--selfplay-games", "4")
        }
        if ($Quick) { $pyArgs += "--quick" }
        $pyArgs += "--compare"
        $pyArgs += $ExtraArgs

        python @pyArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
finally {
    Pop-Location
}
