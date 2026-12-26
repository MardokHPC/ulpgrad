@echo off
rem Build and run the device-side checks. Needs a CUDA toolkit; needs a GPU to
rem run, but only nvcc to compile. CI uses the compile half of this.
rem
rem Usage: run.bat [--ftz] [reference-dir]
rem
rem   (no flag)      the golden parity and bound check: host against device,
rem                  bit for bit, on every point of the committed CSV files;
rem                  then harness_selfcheck, the same driver on a two-argument,
rem                  two-output function, a three-argument function and a typed
rem                  bool/int64 fixture with its mutation control; then the
rem                  fp64 line (fifty-two scalar/C1 binary64 functions) and its typed
rem                  fixture with its own mutation control, plus the twenty complex
rem                  analytic binary64 functions in fp64_complex_smoke (72 fp64 slots
rem                  across the two translation units).
rem   --ftz          ftz_check: the same headers compiled -ftz=false and
rem                  -ftz=true in one process, compared bit for bit on the
rem                  golden sample and on every float32 subnormal argument.
rem
rem The golden reference directory is the second argument and it is required by
rem the program: this script only defaults it to the copy inside the repository,
rem relative to its own directory.
rem
rem Set VCVARS or NVCC to override the discovery in ..\..\experiments\find_toolchain.bat.
setlocal
pushd "%~dp0"

set "MODE=plain"
if /I "%~1"=="--ftz" set "MODE=ftz"
set "REFERENCE=%~1"
if /I "%MODE%"=="ftz" set "REFERENCE=%~2"
if not defined REFERENCE set "REFERENCE=..\..\data\reference"

if not defined VCVARS call "%~dp0..\..\experiments\find_toolchain.bat"
if errorlevel 1 exit /b 1
if not exist "%NVCC%" (
  echo ERROR: nvcc not found. Install a CUDA toolkit, or set NVCC to its full path.
  exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 exit /b 1

rem tools\ is on the include path because the golden-file reader lives there and
rem is the same header the host tools use. The -I pairs stay inline: a path with
rem a space has to keep its quotes, and cmd does not survive them inside a variable.
set "NVCC_PREPEND_FLAGS=--allow-unsupported-compiler"
set "NVCC_FLAGS=-arch=sm_75 -std=c++17 -O2"
if /I "%MODE%"=="ftz" goto ftz

"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -o exp_smoke.exe exp_smoke.cu
if errorlevel 1 exit /b 1

exp_smoke.exe "%REFERENCE%"
set "RC=%errorlevel%"
if "%RC%"=="77" (
  echo [ SKIPPED ] no CUDA device: compile check only
  popd
  endlocal & exit /b 0
)
if not "%RC%"=="0" (
  popd
  endlocal & exit /b %RC%
)

"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -o harness_selfcheck.exe harness_selfcheck.cu
if errorlevel 1 exit /b 1

harness_selfcheck.exe "%~dp0..\..\tests\data"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  popd
  endlocal & exit /b %RC%
)

rem The fp64 line is a separate translation unit: fifty-two binary64 functions cost
rem the device more registers than the forty-seven float32 ones, and they are opt-in.
"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -o fp64_smoke.exe fp64_smoke.cu
if errorlevel 1 exit /b 1

fp64_smoke.exe "%~dp0..\..\data\reference64"
set "RC=%errorlevel%"
if "%RC%"=="77" (
  echo [ SKIPPED ] no CUDA device: fp64 compile check only
  popd
  endlocal & exit /b 0
)
if not "%RC%"=="0" (
  popd
  endlocal & exit /b %RC%
)

"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -o fp64_selfcheck.exe fp64_selfcheck.cu
if errorlevel 1 exit /b 1

fp64_selfcheck.exe "%~dp0..\..\tests\data"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  popd
  endlocal & exit /b %RC%
)

rem The complex analytic binary64 functions are a third device translation unit:
rem twenty slots kept out of fp64_smoke so its fifty-two-slot harness stays typed.
"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -o fp64_complex_smoke.exe fp64_complex_smoke.cu
if errorlevel 1 exit /b 1

fp64_complex_smoke.exe "%~dp0..\..\data\reference64"
set "RC=%errorlevel%"
if "%RC%"=="77" (
  echo [ SKIPPED ] no CUDA device: fp64 complex compile check only
  popd
  endlocal & exit /b 0
)
popd
endlocal & exit /b %RC%

:ftz
rem Two device translation units, one flag apart, plus the host main. The flags
rem are explicit on both sides so only -ftz can differ.
"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -ftz=false -c ftz_off.cu -o ftz_off.obj
if errorlevel 1 exit /b 1
"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -ftz=true -c ftz_on.cu -o ftz_on.obj
if errorlevel 1 exit /b 1
"%NVCC%" %NVCC_FLAGS% -I "%~dp0..\..\include" -I "%~dp0..\..\tools" -c ftz_check.cu -o ftz_check.obj
if errorlevel 1 exit /b 1
"%NVCC%" -arch=sm_75 ftz_off.obj ftz_on.obj ftz_check.obj -o ftz_check.exe
if errorlevel 1 exit /b 1

ftz_check.exe "%REFERENCE%"
set "RC=%errorlevel%"
if "%RC%"=="77" (
  echo [ SKIPPED ] no CUDA device: compile check only
  popd
  endlocal & exit /b 0
)
popd
endlocal & exit /b %RC%
