@echo off
rem Compare CPU 1 thread, CPU N threads and CPU N threads + GPU, then graph the results.
rem Usage (from the repo root):
rem   tools\run_compare.bat                       -- Xue set anchored on 0177
rem   tools\run_compare.bat anchor.jpg b.jpg c.jpg ...   -- your own images, anchor first
rem Override with environment variables, e.g.  set THREADS=12 ^& set RUNS=5
setlocal
if "%THREADS%"=="" set THREADS=20
if "%RUNS%"=="" set RUNS=3
if "%LEVELS%"=="" set LEVELS=6
if "%FEATURES%"=="" set FEATURES=1800
if "%EXE%"=="" set EXE=build-cuda\Release\stitcher.exe

set IMAGES=%*
if "%IMAGES%"=="" set IMAGES=data\xue\DSC_0177.jpg data\xue\DSC_0175.jpg data\xue\DSC_0176.jpg data\xue\DSC_0178.jpg data\xue\DSC_0179.jpg

if not exist "%EXE%" (
  echo %EXE% not found. Build it with: cmake --build build-cuda --config Release --parallel
  exit /b 1
)

python tools\compare_pipeline.py "%EXE%" %IMAGES% --threads %THREADS% --runs %RUNS% --levels %LEVELS% --features %FEATURES%
if errorlevel 1 exit /b 1
python tools\plot_compare.py
