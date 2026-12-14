@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist .venv\Scripts\python.exe (
    echo Run setup.bat first.
    popd
    exit /b 1
)
if "%~1"=="" (
    .venv\Scripts\python.exe -m dft_ai_sim.cli setup menu
) else (
    .venv\Scripts\python.exe -m dft_ai_sim.cli %*
)
set "result=%errorlevel%"
popd
exit /b %result%
