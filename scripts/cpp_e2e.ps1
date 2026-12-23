<#
.SYNOPSIS
    End-to-end proof that the C++ trainer works on this machine.

.DESCRIPTION
    Builds trainer-cpp, runs a deliberately tiny training loop against the real
    Rust engine in a temporary run directory, validates the run artifacts
    (state.json, metrics.jsonl, matches.jsonl, models/gen001.psw), asks the Rust
    engine to load the exported .psw (evalnnue with a FEN on stdin), serves the
    C++ dashboard on a local port and checks GET /api/state, /api/metrics and /,
    then cleans up and prints a PASS/FAIL summary with the measured numbers.

    The tiny loop is run through the ps-trainer CLI when it exposes the needed
    subcommands:
        ps-trainer.exe loop --run-dir <tmp> --generations 1 --config <tiny json>
        ps-trainer.exe dashboard --run-dir <tmp> --port 8011
    When the CLI does not have them yet, the script compiles a small temporary
    harness against the trainer's own object files that drives the same
    ps::Orchestrator / ps::HttpServer APIs as tests/test_orchestrator.cpp
    end_to_end_tiny_run and tests/test_http.cpp end_to_end_socket_roundtrip.

.PARAMETER SkipBuild
    Reuse the existing build\ps-trainer.exe instead of rebuilding.

.PARAMETER KeepRunDir
    Do not delete the temporary run directory at the end (prints its path).

.PARAMETER Port
    Dashboard port for the live HTTP check (default 8011).

.PARAMETER TimeoutSec
    Timeout for the training loop (default 600 seconds).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\cpp_e2e.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\cpp_e2e.ps1 -KeepRunDir -Port 8012
#>
param(
    [switch]$SkipBuild,
    [switch]$KeepRunDir,
    [int]$Port = 8011,
    [int]$TimeoutSec = 600
)

$ErrorActionPreference = "Stop"

$Root       = Split-Path -Parent $PSScriptRoot
$TrainerCpp = Join-Path $Root "trainer-cpp"
$BuildDir   = Join-Path $TrainerCpp "build"
$Exe        = Join-Path $BuildDir "ps-trainer.exe"
$TestExe    = Join-Path $BuildDir "ps-tests.exe"
$BuildPs1   = Join-Path $TrainerCpp "build.ps1"
$Engine     = Join-Path $Root "target\release\pawnstorm.exe"
$Gxx        = "C:\msys64\ucrt64\bin\g++.exe"
$StartPos   = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# --- result collection -------------------------------------------------------
$script:Checks = New-Object System.Collections.Generic.List[object]
$script:DashboardProcess = $null

function Add-Check {
    param([string]$Name, [bool]$Ok, [string]$Detail = "")
    $script:Checks.Add([pscustomobject]@{ Name = $Name; Ok = $Ok; Detail = $Detail })
    $tag = if ($Ok) { "PASS" } else { "FAIL" }
    Write-Host ("  [{0}] {1}{2}" -f $tag, $Name, $(if ($Detail) { " - $Detail" } else { "" }))
}

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host "== $Title =="
}

# Quotes one argument for Start-Process -ArgumentList (a single string).
function Format-Arg {
    param([string]$Arg)
    if ($Arg -match '[\s"]') { return '"' + ($Arg -replace '"', '\"') + '"' }
    return $Arg
}

# Runs an exe with a hard timeout; stdout/stderr go to the given files.
# Returns @{ ExitCode; TimedOut }.
# Uses a .NET Process instead of Start-Process: Windows PowerShell 5.1 never
# fills in ExitCode on a Start-Process -PassThru object once the process exits.
function Invoke-Exe {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$OutFile,
        [string]$ErrFile,
        [string]$WorkDir = "",
        [int]$Timeout = 600
    )
    $argLine = ($Arguments | ForEach-Object { Format-Arg $_ }) -join ' '
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $FilePath
    $startInfo.Arguments = $argLine
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.CreateNoWindow = $true
    if ($WorkDir) { $startInfo.WorkingDirectory = $WorkDir }

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $startInfo
    if (-not $proc.Start()) {
        return @{ ExitCode = -1; TimedOut = $false }
    }
    $outTask = $proc.StandardOutput.ReadToEndAsync()
    $errTask = $proc.StandardError.ReadToEndAsync()
    $exited = $proc.WaitForExit($Timeout * 1000)
    if (-not $exited) {
        try { $proc.Kill() } catch { }
        try { $null = $proc.WaitForExit(10000) } catch { }
    } else {
        $proc.WaitForExit()  # flush the redirected streams
    }
    try { [System.IO.File]::WriteAllText($OutFile, $outTask.Result) } catch { }
    try { [System.IO.File]::WriteAllText($ErrFile, $errTask.Result) } catch { }
    if (-not $exited) {
        return @{ ExitCode = -1; TimedOut = $true }
    }
    return @{ ExitCode = $proc.ExitCode; TimedOut = $false }
}

# True when ps-trainer.exe has a real implementation for `$Name`.
# Probes in the temp directory (so an accidentally started default run cannot
# touch the repository) with a short timeout.
function Test-CliCommand {
    param([string]$Name, [string]$ProbeDir)
    if (-not (Test-Path -LiteralPath $Exe)) { return $false }
    $out = Join-Path $ProbeDir "probe-$Name.out"
    $err = Join-Path $ProbeDir "probe-$Name.err"
    $probeRun = Join-Path $ProbeDir "probe-$Name-run"
    $result = Invoke-Exe -FilePath $Exe `
        -Arguments @($Name, "--help", "--run-dir", $probeRun, "--generations", "0") `
        -OutFile $out -ErrFile $err -WorkDir $ProbeDir -Timeout 20
    if ($result.TimedOut) { return $false }
    $text = ((Get-Content -Raw -Path $out -ErrorAction SilentlyContinue) +
             (Get-Content -Raw -Path $err -ErrorAction SilentlyContinue))
    if ($text -match 'not implemented') { return $false }
    return $true
}

function Read-JsonLines {
    param([string]$Path)
    $records = New-Object System.Collections.Generic.List[object]
    if (-not (Test-Path -LiteralPath $Path)) { return , $records }
    foreach ($line in Get-Content -LiteralPath $Path) {
        if (-not $line.Trim()) { continue }
        try { $records.Add(($line | ConvertFrom-Json)) } catch { }
    }
    return , $records
}

function Get-Metric {
    param($Records, [string]$Phase)
    $hits = @($Records | Where-Object { $_.phase -eq $Phase })
    if ($hits.Count -eq 0) { return $null }
    return $hits[-1]
}

# --- temp run directory -------------------------------------------------------
$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$TempRoot = Join-Path $env:TEMP "ps-cpp-e2e-$Stamp-$PID"
New-Item -ItemType Directory -Force -Path $TempRoot | Out-Null
$RunDir = Join-Path $TempRoot "run"
$ConfigPath = Join-Path $TempRoot "tiny-config.json"
$LoopOut = Join-Path $TempRoot "loop.out"
$LoopErr = Join-Path $TempRoot "loop.err"
$DashOut = Join-Path $TempRoot "dashboard.out"
$DashErr = Join-Path $TempRoot "dashboard.err"

Write-Host "Pawnstorm C++ trainer end-to-end check"
Write-Host "  project: $Root"
Write-Host "  run dir: $RunDir"

try {
    # ------------------------------------------------------------------
    Write-Section "build"
    if ($SkipBuild) {
        Add-Check "build skipped (-SkipBuild)" (Test-Path -LiteralPath $Exe) $Exe
    } else {
        & powershell -NoProfile -ExecutionPolicy Bypass -File $BuildPs1
        if ($LASTEXITCODE -ne 0) { throw "trainer-cpp build failed (exit $LASTEXITCODE)" }
        Add-Check "trainer-cpp build" (Test-Path -LiteralPath $Exe) "build.ps1 -> $Exe"
    }
    if (-not (Test-Path -LiteralPath $Exe)) { throw "ps-trainer.exe not found at $Exe" }

    Add-Check "Rust engine present" (Test-Path -LiteralPath $Engine) $Engine
    if (-not (Test-Path -LiteralPath $Engine)) {
        throw "target\release\pawnstorm.exe is missing - run cargo build --release first"
    }

    # ------------------------------------------------------------------
    Write-Section "tiny training loop (1 generation, 2 self-play games depth 2, 4 steps, 2 eval games)"

    $cliLoop = Test-CliCommand -Name "loop" -ProbeDir $TempRoot
    $cliDashboard = Test-CliCommand -Name "dashboard" -ProbeDir $TempRoot
    $loopRan = $false
    $harnessExe = $null
    $harnessMode = ""

    if ($cliLoop) {
        $tinyConfig = [ordered]@{
            engine_path     = "target/release/pawnstorm.exe"
            openings        = "openings.txt"
            seed            = 1
            generations     = 1
            games_per_gen   = 2
            selfplay_workers = 1
            hash_mb         = 8
            search_depth    = 2
            max_plies       = 40
            steps           = 4
            batch_size      = 8
            eval_games      = 2
            eval_depth      = 2
            gate_min_games  = 1
        }
        Set-Content -LiteralPath $ConfigPath -Value ($tinyConfig | ConvertTo-Json -Depth 4) -Encoding Ascii
        New-Item -ItemType Directory -Force -Path $RunDir | Out-Null

        Write-Host "  > $Exe loop --run-dir `"$RunDir`" --generations 1 --config `"$ConfigPath`""
        $loop = Invoke-Exe -FilePath $Exe `
            -Arguments @("loop", "--run-dir", $RunDir, "--generations", "1", "--config", $ConfigPath) `
            -OutFile $LoopOut -ErrFile $LoopErr -WorkDir $Root -Timeout $TimeoutSec
        if (Test-Path -LiteralPath $LoopOut) { Get-Content -LiteralPath $LoopOut | ForEach-Object { Write-Host "  | $_" } }
        if (Test-Path -LiteralPath $LoopErr) { Get-Content -LiteralPath $LoopErr | ForEach-Object { Write-Host "  | $_" } }
        if ($loop.TimedOut) { $loop.ExitCode = -1 }
        Add-Check "loop exit code 0" ($loop.ExitCode -eq 0) "exit $($loop.ExitCode)$(if ($loop.TimedOut) { ' (timed out)' } else { '' })"
        $loopRan = ($loop.ExitCode -eq 0)
        $harnessMode = "cli"
    } else {
        Write-Host "  ps-trainer.exe has no 'loop' subcommand yet:"
        Write-Host "  building a temporary harness that drives ps::Orchestrator with the"
        Write-Host "  same tiny config as tests/test_orchestrator.cpp end_to_end_tiny_run."
        $harnessMode = "harness"
        $harnessSrc = Join-Path $TempRoot "e2e_harness.cpp"
        $harnessExe = Join-Path $TempRoot "e2e_harness.exe"
        $harnessCode = @'
// Temporary harness generated by scripts/cpp_e2e.ps1: drives the C++ trainer
// APIs directly when the ps-trainer CLI does not expose them yet.
#include "ps/http.hpp"
#include "ps/orchestrator.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "loop" && argc >= 4) {
        // Same config as test_orchestrator.cpp end_to_end_tiny_run.
        ps::RunConfig cfg;
        cfg.run_dir = argv[2];
        cfg.project_root = argv[3];
        cfg.engine_path = "target/release/pawnstorm.exe";
        cfg.openings = "openings.txt";
        cfg.seed = 1;
        cfg.generations = 1;
        cfg.games_per_gen = 2;
        cfg.selfplay_workers = 1;
        cfg.hash_mb = 8;
        cfg.search_depth = 2;
        cfg.max_plies = 40;
        cfg.steps = 4;
        cfg.batch_size = 8;
        cfg.eval_games = 2;
        cfg.eval_depth = 2;
        cfg.gate_min_games = 1;
        ps::Orchestrator orchestrator(cfg);
        return orchestrator.run();
    }
    if (mode == "dashboard" && argc >= 7) {
        // dashboard <port> <project-root> <run-dir> <ready-file> <stop-file>
        const int port = std::atoi(argv[2]);
        const std::string root = argv[3];
        const std::string run_dir = argv[4];
        const std::string ready = argv[5];
        const std::string stop = argv[6];
        ps::HttpServer server("127.0.0.1", static_cast<uint16_t>(port),
                              root + "/trainer/dashboard", run_dir);
        if (!server.start()) {
            std::fprintf(stderr, "cannot listen on port %d\n", port);
            return 1;
        }
        std::thread worker([&server] { server.serve(); });
        std::FILE* file = std::fopen(ready.c_str(), "w");
        if (file) {
            std::fputs("ready\n", file);
            std::fclose(file);
        }
        while (!std::filesystem::exists(stop)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        server.stop();
        worker.join();
        return 0;
    }
    std::fprintf(stderr, "usage: harness loop <run-dir> <project-root>\n");
    return 2;
}
'@
        Set-Content -LiteralPath $harnessSrc -Value $harnessCode -Encoding Ascii

        $gxxDir = Split-Path -Parent $Gxx
        if (($env:PATH -split ";") -notcontains $gxxDir) { $env:PATH = $gxxDir + ";" + $env:PATH }
        $objects = @(Get-ChildItem -Path (Join-Path $BuildDir "obj") -Filter *.o -File |
                     Where-Object { $_.Name -ne "main.o" } | ForEach-Object { $_.FullName })
        if ($objects.Count -eq 0) { throw "no object files in $BuildDir\obj - build first" }
        $gxxArgs = @("-std=c++20", "-O2", "-I", (Join-Path $TrainerCpp "include"), $harnessSrc) +
                   $objects + @("-static", "-lws2_32", "-o", $harnessExe)
        Write-Host "  > g++ e2e_harness.cpp <$($objects.Count) objects> -o e2e_harness.exe"
        & $Gxx @gxxArgs
        if ($LASTEXITCODE -ne 0) { throw "harness compilation failed (exit $LASTEXITCODE)" }

        New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
        Write-Host "  > e2e_harness.exe loop `"$RunDir`" `"$Root`""
        $loop = Invoke-Exe -FilePath $harnessExe `
            -Arguments @("loop", $RunDir, $Root) `
            -OutFile $LoopOut -ErrFile $LoopErr -WorkDir $Root -Timeout $TimeoutSec
        if (Test-Path -LiteralPath $LoopOut) { Get-Content -LiteralPath $LoopOut | ForEach-Object { Write-Host "  | $_" } }
        if (Test-Path -LiteralPath $LoopErr) { Get-Content -LiteralPath $LoopErr | ForEach-Object { Write-Host "  | $_" } }
        Add-Check "tiny loop exit code 0 (harness fallback)" ($loop.ExitCode -eq 0) "exit $($loop.ExitCode)$(if ($loop.TimedOut) { ' (timed out)' } else { '' })"
        $loopRan = ($loop.ExitCode -eq 0)
    }

    # ------------------------------------------------------------------
    Write-Section "run artifacts"
    $MetricsPath = Join-Path $RunDir "metrics.jsonl"
    $StatePath = Join-Path $RunDir "state.json"
    $MatchesPath = Join-Path $RunDir "matches.jsonl"
    $Psw1 = Join-Path $RunDir "models\gen001.psw"
    $Psw0 = Join-Path $RunDir "models\gen000.psw"

    if (-not $loopRan) {
        Write-Host "  loop did not finish: artifact checks skipped"
    } else {
        $state = $null
        if (Test-Path -LiteralPath $StatePath) {
            try { $state = Get-Content -Raw -LiteralPath $StatePath | ConvertFrom-Json } catch { }
        }
        Add-Check "state.json exists and parses" ($null -ne $state) $StatePath
        if ($state) {
            Add-Check "state.json status stopped" ($state.status -eq "stopped") "status=$($state.status) reason=$($state.reason)"
            Add-Check "state.json gen 1" ([int]$state.gen -eq 1) "gen=$($state.gen) best_gen=$($state.best_gen)"
        }

        $metrics = Read-JsonLines -Path $MetricsPath
        Add-Check "metrics.jsonl exists" (Test-Path -LiteralPath $MetricsPath) "$($metrics.Count) records"
        foreach ($phase in @("selfplay", "train", "eval")) {
            $record = Get-Metric -Records $metrics -Phase $phase
            Add-Check "metrics.jsonl has phase '$phase'" ($null -ne $record)
        }

        $matches = Read-JsonLines -Path $MatchesPath
        Add-Check "matches.jsonl has an arena record" ($matches.Count -ge 1) "$($matches.Count) record(s)"

        Add-Check "models/gen000.psw exists" (Test-Path -LiteralPath $Psw0) $Psw0
        Add-Check "models/gen001.psw exists" (Test-Path -LiteralPath $Psw1) $Psw1
        if (Test-Path -LiteralPath $Psw1) {
            $size = (Get-Item -LiteralPath $Psw1).Length
            Add-Check "gen001.psw is non-empty" ($size -gt 0) "$size bytes"
        }
    }

    # ------------------------------------------------------------------
    Write-Section "Rust engine loads the exported network"
    if ($loopRan -and (Test-Path -LiteralPath $Psw1)) {
        $evalText = $StartPos | & $Engine evalnnue $Psw1 2>&1 | Out-String
        $evalCode = $LASTEXITCODE
        $evalValue = $evalText.Trim()
        Add-Check "pawnstorm.exe evalnnue gen001.psw" `
            ($evalCode -eq 0 -and $evalValue -match '^-?\d+$') `
            "startpos evaluation = '$evalValue' (exit $evalCode)"
    } else {
        Write-Host "  no gen001.psw to load: skipped"
    }

    # ------------------------------------------------------------------
    Write-Section "dashboard HTTP check on port $Port"
    $dashStarted = $false
    $readyFile = Join-Path $TempRoot "dashboard.ready"
    $stopFile = Join-Path $TempRoot "dashboard.stop"
    if ($cliDashboard) {
        $dashArgs = @("dashboard", "--run-dir", $RunDir, "--port", "$Port")
        $script:DashboardProcess = Start-Process -FilePath $Exe -ArgumentList (($dashArgs | ForEach-Object { Format-Arg $_ }) -join ' ') `
            -WorkingDirectory $Root -NoNewWindow -PassThru `
            -RedirectStandardOutput $DashOut -RedirectStandardError $DashErr
        $dashStarted = $true
    } elseif ($harnessExe -and (Test-Path -LiteralPath $harnessExe)) {
        $dashArgs = @("dashboard", "$Port", $Root, $RunDir, $readyFile, $stopFile)
        $script:DashboardProcess = Start-Process -FilePath $harnessExe -ArgumentList (($dashArgs | ForEach-Object { Format-Arg $_ }) -join ' ') `
            -WorkingDirectory $Root -NoNewWindow -PassThru `
            -RedirectStandardOutput $DashOut -RedirectStandardError $DashErr
        $dashStarted = $true
    } else {
        Write-Host "  neither the CLI nor the harness can serve the dashboard: skipped"
    }

    if ($dashStarted) {
        $base = "http://127.0.0.1:$Port"
        $stateResp = $null
        for ($attempt = 0; $attempt -lt 80 -and -not $stateResp; $attempt++) {
            try {
                $stateResp = Invoke-WebRequest -Uri "$base/api/state" -UseBasicParsing -TimeoutSec 2
            } catch {
                Start-Sleep -Milliseconds 250
            }
        }
        Add-Check "GET /api/state responds" ($null -ne $stateResp)
        if ($stateResp) {
            $parsed = $null
            try { $parsed = $stateResp.Content | ConvertFrom-Json } catch { }
            Add-Check "GET /api/state is JSON" ($null -ne $parsed) $stateResp.Content.Trim()
            $metricsResp = Invoke-WebRequest -Uri "$base/api/metrics" -UseBasicParsing -TimeoutSec 5
            $metricsParsed = $null
            try { $metricsParsed = $metricsResp.Content | ConvertFrom-Json } catch { }
            Add-Check "GET /api/metrics is a JSON array" ($null -ne $metricsParsed -and $metricsParsed -is [array]) "$(@($metricsParsed).Count) record(s)"
            $indexResp = Invoke-WebRequest -Uri "$base/" -UseBasicParsing -TimeoutSec 5
            Add-Check "GET / serves the dashboard page" ($indexResp.StatusCode -eq 200 -and $indexResp.Content -match '<html') "HTTP $($indexResp.StatusCode), $($indexResp.Content.Length) chars"
        }
        foreach ($log in @($DashOut, $DashErr)) {
            if (Test-Path -LiteralPath $log) {
                $text = Get-Content -Raw -LiteralPath $log -ErrorAction SilentlyContinue
                if ($text) { Write-Host "  dashboard: $($text.Trim())" }
            }
        }

        if ($script:DashboardProcess -and -not $script:DashboardProcess.HasExited) {
            if ($cliDashboard) {
                try { $script:DashboardProcess.Kill() } catch { }
            } else {
                if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }
                New-Item -ItemType File -Path $stopFile -Force | Out-Null
                if (-not $script:DashboardProcess.WaitForExit(15000)) {
                    try { $script:DashboardProcess.Kill() } catch { }
                }
            }
        }
        $script:DashboardProcess = $null
    }

    # ------------------------------------------------------------------
    Write-Section "measured numbers"
    if ($loopRan) {
        $metrics = Read-JsonLines -Path $MetricsPath
        $selfplay = Get-Metric -Records $metrics -Phase "selfplay"
        if ($selfplay) {
            Write-Host ("  self-play : {0} games in {1}s = {2} games/s, {3} positions/s" -f `
                $selfplay.games, $selfplay.elapsed_s, $selfplay.games_per_sec, $selfplay.positions_per_sec)
        }
        $trainRecords = @($metrics | Where-Object { $_.phase -eq "train" })
        if ($trainRecords.Count -gt 0) {
            $last = $trainRecords[-1]
            $avg = ($trainRecords | Measure-Object -Property samples_per_sec -Average).Average
            Write-Host ("  training  : {0} steps, last loss {1:N4} (value {2:N4}, policy {3:N4}), avg {4:N0} samples/s" -f `
                $trainRecords.Count, $last.loss, $last.value_loss, $last.policy_loss, $avg)
        }
        $eval = Get-Metric -Records $metrics -Phase "eval"
        if ($eval) {
            Write-Host ("  eval      : {0} games, score {1:N3}, Elo {2:+0.0;-0.0;0} +/- {3:N1}, gate {4} ({5})" -f `
                $eval.eval_games, $eval.eval_score, $eval.elo, $eval.elo_err, $eval.gate_accept, $eval.gate_reason)
        }
    } else {
        Write-Host "  no completed loop: no numbers"
    }
}
catch {
    Add-Check "script completed" $false $_.Exception.Message
    Write-Host "  error: $($_.Exception.Message)"
}
finally {
    if ($script:DashboardProcess -and -not $script:DashboardProcess.HasExited) {
        try { $script:DashboardProcess.Kill() } catch { }
    }
    if (-not $KeepRunDir) {
        Remove-Item -Recurse -Force -LiteralPath $TempRoot -ErrorAction SilentlyContinue
    } else {
        Write-Host ""
        Write-Host "run dir kept: $TempRoot"
    }
}

# --- summary -------------------------------------------------------------------
Write-Host ""
Write-Host "== summary =="
$failed = @($script:Checks | Where-Object { -not $_.Ok })
foreach ($check in $script:Checks) {
    Write-Host ("  {0,-4} {1}" -f $(if ($check.Ok) { "PASS" } else { "FAIL" }), $check.Name)
}
Write-Host ""
if ($failed.Count -eq 0) {
    Write-Host "RESULT: PASS ($($script:Checks.Count) check(s))"
    exit 0
} else {
    Write-Host "RESULT: FAIL ($($failed.Count)/$($script:Checks.Count) check(s) failed)"
    exit 1
}
