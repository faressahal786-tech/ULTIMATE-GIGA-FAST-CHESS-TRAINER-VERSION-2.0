# Pawnstorm speed benchmark harness (PowerShell port of the former run_bench.py).
# Measures the engine with the real binary, appends one JSON line to
# benchmarks/history.jsonl and can diff against the previous entry.
#
# Examples:
#   .\benchmarks\run_bench.ps1
#   .\benchmarks\run_bench.ps1 -Weights data\random.psw -SelfplayGames 4 -Compare
#   .\benchmarks\run_bench.ps1 -Quick -NoHistory
param(
    [int]$Repeat = 3,
    [int]$SelfplayGames = 0,
    [int]$Depth = 7,
    [string]$Weights = "",
    [switch]$Compare,
    [switch]$Quick,
    [switch]$NoHistory,
    [string]$JsonOut = "",
    [switch]$Debug
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Profile = if ($Debug) { "debug" } else { "release" }
$Exe = Join-Path $Root "target\$Profile\pawnstorm.exe"
if (-not (Test-Path $Exe)) { throw "engine not built: $Exe - run cargo build --release first" }
if ($Quick) { $Repeat = 1 }
$History = Join-Path $PSScriptRoot "history.jsonl"

function Invoke-Engine([string[]]$EngineArgs) {
    $out = & $Exe @EngineArgs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { throw "command failed: $Exe $($EngineArgs -join ' ')`n$out" }
    return $out
}

function Get-Knps([string]$Text, [string]$Label) {
    $m = [regex]::Match($Text, "$Label.*?=\s*([\d.]+)\s*knps")
    if ($m.Success) { return [double]$m.Groups[1].Value }
    return $null
}

function Get-Hardware {
    $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
    $cores = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
    $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
    $gpu = $null
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $line = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1
        if ($line) { $gpu = $line.Trim() }
    }
    return [ordered]@{ cpu = $cpu; physical_cores = $cores; ram_gb = $ram; gpu = $gpu }
}

$perftKnps = @()
$searchKnps = @()
$perftNodes = $null
$searchNodes = $null
for ($i = 0; $i -lt $Repeat; $i++) {
    $out = Invoke-Engine @("bench")
    $m = [regex]::Match($out, "perft suite: (\d+) nodes")
    if ($m.Success) { $perftNodes = [long]$m.Groups[1].Value }
    $perftKnps += Get-Knps $out "perft suite"

    $out = Invoke-Engine @("bench", "search")
    $m = [regex]::Match($out, "search bench: (\d+) nodes")
    if ($m.Success) { $searchNodes = [long]$m.Groups[1].Value }
    $searchKnps += Get-Knps $out "search bench"
    Write-Host "repeat $($i + 1)/$Repeat done"
}

$record = [ordered]@{
    ts            = [math]::Round([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0, 3)
    iso           = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss")
    profile       = $Profile
    commit        = (& git -C $Root rev-parse --short HEAD 2>$null)
    dirty         = [bool](& git -C $Root status --porcelain 2>$null)
    repeat        = $Repeat
    hardware      = Get-Hardware
    perft_nodes   = $perftNodes
    perft_knps    = ($perftKnps | Measure-Object -Maximum).Maximum
    search_nodes  = $searchNodes
    search_knps   = ($searchKnps | Measure-Object -Maximum).Maximum
}

$weightsCandidate = $null
if ($Weights) {
    if (Test-Path (Join-Path $Root $Weights)) { $weightsCandidate = (Join-Path $Root $Weights) }
    elseif (Test-Path $Weights) { $weightsCandidate = $Weights }
}
if ($weightsCandidate) {
    $weightsPath = (Resolve-Path $weightsCandidate).Path
    $script = "setoption name EvalFile value $weightsPath`nposition startpos`ngo movetime 2000`nquit"
    $out = $script | & $Exe uci 2>&1 | Out-String
    $npsValues = [regex]::Matches($out, "nps (\d+)") | ForEach-Object { [long]$_.Groups[1].Value }
    if ($npsValues) {
        $record.nnue_search_knps = [math]::Round(($npsValues | Measure-Object -Maximum).Maximum / 1000.0, 1)
        $record.nnue_weights = Split-Path $weightsPath -Leaf
    }
}

if ($SelfplayGames -gt 0) {
    $tmp = Join-Path (Join-Path $Root "benchmarks") "_selfplay_bench.bin"
    $out = Invoke-Engine @("selfplay", "--games", "$SelfplayGames", "--depth", "$Depth", "--workers", "1", "--hash", "32", "--out", $tmp)
    $m = [regex]::Match($out, "([\d.]+) games/s, (\d+) pos/s")
    if ($m.Success) {
        $record.selfplay_games_per_sec = [double]$m.Groups[1].Value
        $record.selfplay_positions_per_sec = [long]$m.Groups[2].Value
    }
    Get-ChildItem (Split-Path $tmp -Parent) -Filter "_selfplay_bench*.bin" | Remove-Item -Force
}

if (-not $NoHistory) {
    Add-Content -Path $History -Value ($record | ConvertTo-Json -Compress) -Encoding utf8
}

$text = $record | ConvertTo-Json -Depth 4
if ($JsonOut) { Set-Content -Path $JsonOut -Value $text -Encoding utf8 } else { Write-Output $text }

if ($Compare -and (Test-Path $History)) {
    $lines = Get-Content $History | Where-Object { $_.Trim() }
    if ($lines.Count -ge 2) {
        $prev = $lines[-2] | ConvertFrom-Json
        Write-Host "`ncomparison with previous history entry:"
        Write-Host ("  previous: {0}  profile={1}  commit={2}" -f $prev.iso, $prev.profile, $prev.commit)
        Write-Host ("  current : {0}  profile={1}  commit={2}" -f $record.iso, $record.profile, $record.commit)
        Write-Host ("{0,-32} {1,14} {2,14} {3,10}" -f "metric", "previous", "new", "change")
        foreach ($key in @("perft_knps", "search_knps", "search_nodes", "nnue_search_knps", "selfplay_games_per_sec", "selfplay_positions_per_sec")) {
            $old = $prev.$key
            $new = $record[$key]
            if ($null -eq $old -or $null -eq $new) { continue }
            $change = if ([double]$old -ne 0) { 100.0 * ([double]$new - [double]$old) / [double]$old } else { 0 }
            Write-Host ("{0,-32} {1,14:N1} {2,14:N1} {3,9:N1}%" -f $key, $old, $new, $change)
        }
    }
}
