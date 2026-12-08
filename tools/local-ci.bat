@echo off
rem One command for the local matrix: configure, build and ctest with the local MSVC,
rem and the exit code of the first step that failed. Nothing here is tied to one
rem machine: vcvars64 is found by experiments\find_toolchain.bat, not by a path.
rem Set VCVARS before calling this file to use a different toolset.
setlocal
pushd "%~dp0.."

if not defined VCVARS call "%~dp0..\experiments\find_toolchain.bat"
if errorlevel 1 goto :fail_setup
call "%VCVARS%" >nul
if errorlevel 1 goto :fail_setup

where ninja >nul 2>nul
if errorlevel 1 (
    echo local-ci: ninja is not on PATH; install it or pass -G Ninja yourself
    goto :fail_setup
)

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
if errorlevel 1 goto :fail
cmake --build build
if errorlevel 1 goto :fail
ctest --test-dir build --output-on-failure
if errorlevel 1 goto :fail

echo local-ci: green
popd
endlocal & exit /b 0

:fail
set "RC=%errorlevel%"
echo local-ci: failed, exit code %RC%
popd
endlocal & exit /b %RC%

:fail_setup
popd
endlocal & exit /b 1
