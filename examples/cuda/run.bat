@echo off
rem Build and run the CUDA example on this machine: run.bat [arch]
rem
rem arch defaults to sm_75 (RTX 20xx). The binary and every object land in this
rem directory and are gitignored; nothing is installed. Set VCVARS or NVCC before
rem calling to override the discovery in ..\..\experiments\find_toolchain.bat.
setlocal EnableExtensions
pushd "%~dp0"

set "ARCH=%~1"
if not defined ARCH set "ARCH=sm_75"

if not defined VCVARS call "%~dp0..\..\experiments\find_toolchain.bat"
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)
if not defined NVCC (
    echo ERROR: nvcc not found. Install a CUDA toolkit, or set NVCC to its full path.
    popd
    endlocal & exit /b 1
)
call "%VCVARS%" >nul
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)

"%NVCC%" -arch=%ARCH% -std=c++17 -O2 -I "%~dp0..\..\include" -o gelu.exe gelu.cu
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)

echo.
echo === run ===
gelu.exe
set "RC=%errorlevel%"
echo === exit %RC% ===
popd
endlocal & exit /b %RC%
