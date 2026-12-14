@echo off
call "%~dp0start_research.bat" setup configure-models
exit /b %errorlevel%
