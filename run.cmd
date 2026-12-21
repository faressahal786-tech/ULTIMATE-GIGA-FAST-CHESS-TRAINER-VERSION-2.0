@echo off
rem Double-clickable launcher for Pawnstorm: opens the chess UI.
rem With arguments, runs the engine CLI in this console instead
rem (e.g. run.cmd perft 5, run.cmd uci, run.cmd play).
cd /d "%~dp0"

rem The pinned GNU toolchain may need MSYS2 binutils (dlltool/as) when the
rem egui dependency tree is built from scratch.
where dlltool >nul 2>nul
if errorlevel 1 if exist "C:\msys64\ucrt64\bin\dlltool.exe" set "PATH=C:\msys64\ucrt64\bin;%PATH%"

if not exist "target\release\pawnstorm.exe" cargo build --release
if errorlevel 1 exit /b 1

if "%~1"=="" (
    start "" "target\release\pawnstorm.exe"
) else (
    cmd /k "target\release\pawnstorm.exe %*"
)
