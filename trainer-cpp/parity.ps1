<#
.SYNOPSIS
    Cross-language parity check: Python reference trainer vs the C++ trainer.

.DESCRIPTION
    Regenerates the deterministic parity fixtures with
    trainer/pawnstorm_trainer/dump_for_cpp.py, then builds the C++ tests and runs
    them. The test executable has no name filter, so its output is filtered to the
    single parity test registered by trainer-cpp/tests/test_parity.cpp; the
    PASS/FAIL summary at the end reflects only that test (the rest of the suite can
    contain unrelated failures).

.PARAMETER OutDir
    Fixture directory (default: %TEMP%\pawnstorm-parity).

.PARAMETER Keep
    Reuse existing fixtures instead of regenerating them.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File trainer-cpp\parity.ps1
#>
param(
    [string]$OutDir = (Join-Path ([System.IO.Path]::GetTempPath()) "pawnstorm-parity"),
    [switch]$Keep
)

$ErrorActionPreference = "Stop"

$Root        = Split-Path -Parent $PSScriptRoot
$DumpScript  = Join-Path $Root "trainer\pawnstorm_trainer\dump_for_cpp.py"
$BuildScript = Join-Path $PSScriptRoot "build.ps1"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "PARITY: FAIL - python not found on PATH"
    exit 1
}

if (-not $Keep -and (Test-Path $OutDir)) {
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "generating parity fixtures in $OutDir"
& python $DumpScript --out $OutDir
if ($LASTEXITCODE -ne 0) {
    Write-Host "PARITY: FAIL - fixture generation failed (exit $LASTEXITCODE)"
    exit 1
}

$env:PS_PARITY_DIR = (Resolve-Path $OutDir).Path

Write-Host "building and running the C++ tests"
# 2>&1 turns native stderr into error records, which "Stop" would abort on.
$ErrorActionPreference = "Continue"
$output = & powershell -NoProfile -ExecutionPolicy Bypass -File $BuildScript -Test 2>&1
$buildExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"
$lines = @($output | ForEach-Object { [string]$_ })

# -- filter the exe output down to the parity test ----------------------------
$Name = "parity_with_python_trainer"
$Start = -1
for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match "\[ RUN      \] $Name") {
        $Start = $i
        break
    }
}

$Verdict = "MISSING"
if ($Start -ge 0) {
    for ($i = $Start; $i -lt $lines.Count; $i++) {
        Write-Host $lines[$i]
        if ($lines[$i] -match "\[       OK \] $Name") {
            $Verdict = "PASS"
            break
        }
        if ($lines[$i] -match "\[  FAILED  \] $Name") {
            $Verdict = "FAIL"
            break
        }
    }
}

Write-Host ""
if ($Verdict -eq "PASS") {
    Write-Host "PARITY: PASS"
    if ($buildExit -ne 0) {
        Write-Host "(note: the full test suite exited $buildExit - unrelated test failures)"
    }
    exit 0
}

if ($Verdict -eq "MISSING") {
    Write-Host "PARITY: FAIL - the parity test did not run (build or test executable failed, exit $buildExit)"
    Write-Host "--- last 40 lines of the build log ---"
    $lines | Select-Object -Last 40 | ForEach-Object { Write-Host $_ }
} else {
    Write-Host "PARITY: FAIL"
}
exit 1
