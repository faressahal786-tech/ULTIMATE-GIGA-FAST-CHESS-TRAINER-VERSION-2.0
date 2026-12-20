@echo off
rem Double-clickable launcher: keeps the console open after the engine exits.
cd /d "%~dp0"
cmd /k "target\release\pawnstorm.exe %*"
