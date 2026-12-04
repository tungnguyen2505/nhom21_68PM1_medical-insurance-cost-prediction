@echo off
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m jupyterlab "03_SourceCode\notebooks"
if errorlevel 1 pause
