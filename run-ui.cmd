@echo off
setlocal
cd /d "%~dp0"

rem The pinned GNU toolchain needs dlltool/as on PATH for the windows-* crates.
where dlltool >nul 2>nul
if errorlevel 1 if exist "C:\msys64\ucrt64\bin\dlltool.exe" set "PATH=C:\msys64\ucrt64\bin;%PATH%"

cargo build --release -p pawnstorm-ui
if errorlevel 1 (
    echo.
    echo Build failed - the UI was not started.
    exit /b 1
)

start "" "target\release\pawnstorm-ui.exe"
endlocal
