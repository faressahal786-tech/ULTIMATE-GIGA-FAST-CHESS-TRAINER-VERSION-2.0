<#
.SYNOPSIS
    Builds the Pawnstorm C++ trainer (and optionally its tests) with MSYS2 UCRT GCC.

.DESCRIPTION
    Compiles every src/*.cpp into build/obj/ incrementally - an object is only
    rebuilt when its .cpp or any header is newer than it (or the flag set
    changed) - then links build/ps-trainer.exe.

    With -Test it also builds build/ps-tests.exe from tests/*.cpp plus all src
    objects except main.cpp, and runs it.

    A PowerShell script is used instead of a Makefile because the project path
    contains spaces, which breaks GNU make.

.PARAMETER Release
    Optimized build: -O3 -flto -DNDEBUG instead of -O2 -g.

.PARAMETER Test
    Also build and run the test executable.

.PARAMETER Clean
    Delete build/ before building.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Test

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Release
#>
param(
    [switch]$Release,
    [switch]$Test,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$Root       = $PSScriptRoot
$GXX        = "C:\msys64\ucrt64\bin\g++.exe"
$IncludeDir = Join-Path $Root "include"
$SrcDir     = Join-Path $Root "src"
$TestsDir   = Join-Path $Root "tests"
$BuildDir   = Join-Path $Root "build"
$ObjDir     = Join-Path $BuildDir "obj"
$TestObjDir = Join-Path $ObjDir "tests"

if ($Clean -and (Test-Path $BuildDir)) {
    Remove-Item -Recurse -Force $BuildDir
}

if (-not (Test-Path $GXX)) {
    throw "g++ not found at '$GXX' - install MSYS2 UCRT64 or edit `$GXX in build.ps1"
}

# cc1plus and friends load DLLs from the compiler's own bin directory, so make
# sure it is on PATH even when MSYS2 was never added to the environment.
$GxxDir = Split-Path -Parent $GXX
if (($env:PATH -split ";") -notcontains $GxxDir) {
    $env:PATH = $GxxDir + ";" + $env:PATH
}

$Flags = @("-std=c++20", "-O2", "-g", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-march=native")
if ($Release) {
    $Flags = @("-std=c++20", "-O3", "-flto", "-DNDEBUG", "-Wall", "-Wextra",
               "-Wno-unused-parameter", "-march=native")
}

# Libraries passed at link time. -static links the GCC runtime (libstdc++,
# libgcc, winpthread) into the exe so it runs without MSYS2 on PATH; Windows
# system DLLs (ws2_32, kernel32, ...) stay dynamic imports.
$LinkLibs = @("-static", "-lws2_32")

New-Item -ItemType Directory -Force -Path $BuildDir, $ObjDir, $TestObjDir | Out-Null

# --- flag stamp: a changed flag set forces a full rebuild --------------------
$StampPath = Join-Path $BuildDir "flags.txt"
$Stamp = ($Flags + $LinkLibs) -join " "
$FlagsChanged = $true
if (Test-Path $StampPath) {
    $FlagsChanged = ((Get-Content -Raw -Path $StampPath).Trim() -ne $Stamp)
}
if ($FlagsChanged) {
    Get-ChildItem -Path $ObjDir -Recurse -File -Filter *.o -ErrorAction SilentlyContinue |
        Remove-Item -Force
    Set-Content -Path $StampPath -Value $Stamp
}

# --- newest header: any header change rebuilds the objects it may affect -----
$NewestHeader = [datetime]::MinValue
if (Test-Path $IncludeDir) {
    $Headers = @(Get-ChildItem -Path $IncludeDir -Recurse -File -Include *.hpp, *.h)
    if ($Headers.Count -gt 0) {
        $NewestHeader = ($Headers | Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum
    }
}

function Test-NeedsRebuild {
    param([string]$Source, [string]$Object)
    if (-not (Test-Path $Object)) { return $true }
    $ObjectTime = (Get-Item -Path $Object).LastWriteTimeUtc
    if ((Get-Item -Path $Source).LastWriteTimeUtc -gt $ObjectTime) { return $true }
    return $NewestHeader -gt $ObjectTime
}

function Test-NeedsLink {
    param([string]$Exe, [string[]]$Objects)
    if (-not (Test-Path $Exe)) { return $true }
    $ExeTime = (Get-Item -Path $Exe).LastWriteTimeUtc
    foreach ($Object in $Objects) {
        if ((Get-Item -Path $Object).LastWriteTimeUtc -gt $ExeTime) { return $true }
    }
    return $false
}

$script:CompiledCount = 0
$script:UpToDateCount = 0

function Invoke-Compile {
    param([string]$Source, [string]$Object)
    if (-not (Test-NeedsRebuild -Source $Source -Object $Object)) {
        $script:UpToDateCount++
        return
    }
    $Timer = [System.Diagnostics.Stopwatch]::StartNew()
    $GxxArgs = $Flags + @("-I", $IncludeDir, "-c", $Source, "-o", $Object)
    & $GXX @GxxArgs
    if ($LASTEXITCODE -ne 0) {
        throw "compilation failed (exit $LASTEXITCODE): $Source"
    }
    $Timer.Stop()
    $script:CompiledCount++
    Write-Host ("[{0,6:N2}s] compile {1}" -f $Timer.Elapsed.TotalSeconds, (Split-Path -Leaf $Source))
}

function Invoke-Link {
    param([string]$Exe, [string[]]$Objects)
    if (-not (Test-NeedsLink -Exe $Exe -Objects $Objects)) {
        Write-Host "up to date: $(Split-Path -Leaf $Exe)"
        return
    }
    $Timer = [System.Diagnostics.Stopwatch]::StartNew()
    $GxxArgs = $Flags + $Objects + $LinkLibs + @("-o", $Exe)
    & $GXX @GxxArgs
    if ($LASTEXITCODE -ne 0) {
        throw "link failed (exit $LASTEXITCODE): $Exe"
    }
    $Timer.Stop()
    Write-Host ("[{0,6:N2}s] link {1}" -f $Timer.Elapsed.TotalSeconds, (Split-Path -Leaf $Exe))
}

# --- build -------------------------------------------------------------------
$TotalTimer = [System.Diagnostics.Stopwatch]::StartNew()

Write-Host "Pawnstorm C++ trainer build ($(if ($Release) { 'release' } else { 'debug' }))"
Write-Host "  compiler: $GXX"
Write-Host "  flags:    $($Flags -join ' ')"

$Sources = @(Get-ChildItem -Path $SrcDir -File -Filter *.cpp | Sort-Object Name)
if ($Sources.Count -eq 0) { throw "no sources found in $SrcDir" }

$MainSource = Join-Path $SrcDir "main.cpp"
$AllObjects = @()
$LibObjects = @()

foreach ($Source in $Sources) {
    $Object = Join-Path $ObjDir ([System.IO.Path]::GetFileNameWithoutExtension($Source.Name) + ".o")
    Invoke-Compile -Source $Source.FullName -Object $Object
    $AllObjects += $Object
    if ($Source.FullName -ne $MainSource) { $LibObjects += $Object }
}

$Exe = Join-Path $BuildDir "ps-trainer.exe"
Invoke-Link -Exe $Exe -Objects $AllObjects

# --- tests ---------------------------------------------------------------------
if ($Test) {
    $TestSources = @(Get-ChildItem -Path $TestsDir -File -Filter *.cpp | Sort-Object Name)
    if ($TestSources.Count -eq 0) { throw "no test sources found in $TestsDir" }

    $TestObjects = @()
    foreach ($Source in $TestSources) {
        $Object = Join-Path $TestObjDir ([System.IO.Path]::GetFileNameWithoutExtension($Source.Name) + ".o")
        Invoke-Compile -Source $Source.FullName -Object $Object
        $TestObjects += $Object
    }

    $TestExe = Join-Path $BuildDir "ps-tests.exe"
    Invoke-Link -Exe $TestExe -Objects ($LibObjects + $TestObjects)

    Write-Host ""
    Write-Host "running $TestExe"
    & $TestExe
    if ($LASTEXITCODE -ne 0) {
        throw "tests failed (exit $LASTEXITCODE)"
    }
}

$TotalTimer.Stop()
Write-Host ""
Write-Host ("done: {0} compiled, {1} up to date, {2:N2}s total" -f `
    $script:CompiledCount, $script:UpToDateCount, $TotalTimer.Elapsed.TotalSeconds)
Write-Host "output: $Exe"
if ($Test) { Write-Host "tests:  $TestExe" }
