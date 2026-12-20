@echo off
rem Linker wrapper: makes the MSYS2 UCRT toolchain available to collect2/ld
rem without requiring a global PATH change. Used by .cargo/config.toml.
set "PATH=C:\msys64\ucrt64\bin;%PATH%"
"C:\msys64\ucrt64\bin\gcc.exe" %*
