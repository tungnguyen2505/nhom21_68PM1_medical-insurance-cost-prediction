@echo off
setlocal
cd /d "%~dp003_SourceCode" || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "PYTHONUTF8=1"
"%~dp0.venv\Scripts\python.exe" -m streamlit run "app.py"
if errorlevel 1 pause
