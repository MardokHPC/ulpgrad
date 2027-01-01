@echo off
rem What libdevice and the `__` intrinsics lose under -ftz=true, on the golden sample.
rem Covers every float32 scalar golden file that has a libdevice or intrinsic counterpart.
rem
rem The same translation unit, ftz_libdevice.cu, compiled twice with nvcc: the only
rem difference between the two binaries is -ftz=false against -ftz=true. Each one
rem measures every point of its function's committed golden file and dumps the raw
rem result bits; tools\ftz_report.py joins the two runs and writes
rem data\ftz-comparison.json and data\ftz-comparison.md. Nothing is committed and
rem nothing outside data\ is written.
rem
rem Usage: ftz_libdevice.bat [reference-dir]
rem
rem Exit codes: 0 measured, 1 a build or the sample failed, 77 no GPU (compile check
rem only, as the other device suites do).
setlocal
pushd "%~dp0..\.."

set "REFERENCE=%~1"
if not defined REFERENCE set "REFERENCE=data\reference"

if not defined VCVARS call "%~dp0..\..\experiments\find_toolchain.bat"
if errorlevel 1 goto fail
if not exist "%NVCC%" (
  echo ERROR: nvcc not found. Install a CUDA toolkit, or set NVCC to its full path.
  goto fail
)
call "%VCVARS%" >nul
if errorlevel 1 goto fail

rem The -I pairs stay inline: a path with a space keeps its quotes, and cmd does not
rem survive them inside a variable.
set "FLAGS=-arch=sm_75 -std=c++17 -O2 -I include -I tools"
set "SRC=tests\device\ftz_libdevice.cu"
set "OFF=tests\device\ftz_libdevice_off.exe"
set "ON=tests\device\ftz_libdevice_on.exe"
set "OFF_DUMP=tests\device\ftz_libdevice_off.bin"
set "ON_DUMP=tests\device\ftz_libdevice_on.bin"
set "OFF_LOG=tests\device\ftz_libdevice_off.log"
set "ON_LOG=tests\device\ftz_libdevice_on.log"

"%NVCC%" %FLAGS% -ftz=false -o "%OFF%" "%SRC%"
if errorlevel 1 goto fail
"%NVCC%" %FLAGS% -ftz=true -o "%ON%" "%SRC%"
if errorlevel 1 goto fail

"%OFF%" "%REFERENCE%" "%OFF_DUMP%" > "%OFF_LOG%"
set "RC=%errorlevel%"
if "%RC%"=="77" (
  echo [ SKIPPED ] no CUDA device: compile check only
  goto done
)
if not "%RC%"=="0" (
  type "%OFF_LOG%"
  goto fail
)

"%ON%" "%REFERENCE%" "%ON_DUMP%" > "%ON_LOG%"
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  type "%ON_LOG%"
  goto fail
)

python tools\ftz_report.py --off-log "%OFF_LOG%" --off-dump "%OFF_DUMP%" --on-log "%ON_LOG%" --on-dump "%ON_DUMP%" --flags "%FLAGS%" --source "%SRC%" --shell bat --output "data\ftz-comparison"
if errorlevel 1 goto fail
echo.
echo run logs: %OFF_LOG%, %ON_LOG%
echo record:   data\ftz-comparison.json, data\ftz-comparison.md

:done
popd
endlocal & exit /b 0

:fail
popd
endlocal & exit /b 1
