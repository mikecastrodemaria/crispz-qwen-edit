@echo off
REM Launches crispz on .venv-nvfp4, for Qwen-Image 2.1 Turbo in native NVFP4.
REM run.bat stays on .venv for the other Qwen models. Arguments are passed to run.bat.
cd /d "%~dp0"
if not exist ".venv-nvfp4\Scripts\python.exe" (
    echo .venv-nvfp4 not found. Create it first:
    echo   py -3.11 -m venv .venv-nvfp4
    echo   .venv-nvfp4\Scripts\python -m pip install -r requirements-nvfp4.txt
    pause
    exit /b 1
)
set CRISPZ_VENV=.venv-nvfp4
call run.bat %*
