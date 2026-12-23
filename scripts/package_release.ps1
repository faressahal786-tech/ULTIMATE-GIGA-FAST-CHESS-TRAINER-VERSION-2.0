# Packages the release: builds the engine and zips the exe with docs/configs.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    cargo build --release

    $version = (Select-String -Path "engine\Cargo.toml" -Pattern '^version = "(.*)"').Matches[0].Groups[1].Value
    $stage = Join-Path $env:TEMP "pawnstorm-$version"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Path $stage | Out-Null

    Copy-Item "target\release\pawnstorm.exe" $stage
    if (Test-Path "trainer-cpp\build\ps-trainer.exe") {
        Copy-Item "trainer-cpp\build\ps-trainer.exe" $stage
        Copy-Item "trainer-cpp\README.md" (Join-Path $stage "TRAINER-CPP.md")
    }
    Copy-Item "README.md", "openings.txt" $stage
    Copy-Item -Recurse "docs" $stage
    Copy-Item -Recurse "configs" $stage
    Copy-Item "run.cmd" $stage
    Set-Content -Path (Join-Path $stage "QUICKSTART.txt") -Value @"
Pawnstorm $version - quick start

1. Double-click pawnstorm.exe to open the chess UI.
2. Click a piece, then click a highlighted square to move.
3. The engine replies automatically. Use the right panel for difficulty,
   hints, undo, analysis and (optionally) training controls.

From a terminal:
  pawnstorm.exe play            terminal chess UI
  pawnstorm.exe uci             UCI engine (for chess GUIs)
  pawnstorm.exe perft 5         movegen speed test
  pawnstorm.exe bench           benchmark suite
  pawnstorm.exe selfplay --help self-play data generation
  pawnstorm.exe arena --help    engine-vs-engine match

Training (native C++ trainer, bundled as ps-trainer.exe):
  ps-trainer.exe loop --run-dir runs\default --generations 10
  ps-trainer.exe dashboard --run-dir runs\default   (then open http://127.0.0.1:8000)

Docs are in the docs folder; training data formats in docs\DATA_FORMAT.md.
"@

    $zip = Join-Path $root "pawnstorm-$version-win64.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Compress-Archive -Path "$stage\*" -DestinationPath $zip
    Write-Host "Packaged $zip"
}
finally {
    Pop-Location
}
