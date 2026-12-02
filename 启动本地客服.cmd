@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -B "%~dp0deployment\local_model\launch.py" start
if errorlevel 1 pause
