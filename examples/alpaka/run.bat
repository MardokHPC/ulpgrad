@echo off
rem Build and run the alpaka example: run.bat cpu  |  run.bat cuda
rem
rem cpu and cuda are two separate build trees, so the GPU build and the host
rem build do not overwrite each other. Nothing is installed and nothing leaves
rem this directory. Set VCVARS or NVCC before calling to override discovery.
setlocal EnableExtensions
pushd "%~dp0"

set "BACKEND=%~1"
if not defined BACKEND set "BACKEND=cpu"
if /i not "%BACKEND%"=="cpu" if /i not "%BACKEND%"=="cuda" (
    echo usage: run.bat [cpu^|cuda]
    popd
    endlocal & exit /b 1
)
if /i "%BACKEND%"=="cuda" (set "WITH_CUDA=ON") else (set "WITH_CUDA=OFF")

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

if /i "%BACKEND%"=="cuda" (
    set "CUDA_ROOT=%NVCC:\bin\nvcc.exe=%"
    cmake -S . -B build-%BACKEND% -G Ninja -DCMAKE_BUILD_TYPE=Release ^
        -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=%WITH_CUDA% ^
        -DCMAKE_CUDA_COMPILER="%NVCC%" -DCUDAToolkit_ROOT="%CUDA_ROOT%"
) else (
    cmake -S . -B build-%BACKEND% -G Ninja -DCMAKE_BUILD_TYPE=Release ^
        -DULPGRAD_ALPAKA_EXAMPLE_WITH_CUDA=%WITH_CUDA%
)
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)
cmake --build build-%BACKEND%
if errorlevel 1 (
    popd
    endlocal & exit /b 1
)

echo.
echo === run ===
build-%BACKEND%\ulpgrad_alpaka_example.exe
set "RC=%errorlevel%"
echo === exit %RC% ===
popd
endlocal & exit /b %RC%
