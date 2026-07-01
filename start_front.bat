@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "start_front.py"
) else (
  python "start_front.py"
)

endlocal
