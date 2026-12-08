@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo First run INSTALL_DEPENDENCIES.bat
 pause
 exit /b 1
)
".venv\Scripts\python.exe" run_geosurface.py
if errorlevel 1 pause
