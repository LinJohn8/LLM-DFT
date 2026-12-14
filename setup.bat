@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist .venv\Scripts\python.exe (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)) else 'Install Python 3.11 through 3.13')" || goto failed
    python -m venv .venv || goto failed
)
.venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 11), (3, 12), (3, 13)) else 'Use Python 3.11 through 3.13 for .venv')" || goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
.venv\Scripts\python.exe -m pip check || goto failed
.venv\Scripts\python.exe -m dft_ai_sim.cli setup initialize || goto failed
popd
exit /b 0
:failed
echo Setup failed. Check Python 3.11 through 3.13 and the error above.
popd
exit /b 1
