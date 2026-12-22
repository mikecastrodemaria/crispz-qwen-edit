@echo off
REM Launches crispz (the Gradio UI) with hardware detection.
REM Uses .venv when it exists; --no-venv (or --system) forces the current Python.
REM When .venv-nvfp4 exists too, asks which one to start; --nvfp4 / --no-nvfp4 answer ahead.

setlocal enabledelayedexpansion
cd /d "%~dp0"

set USE_VENV=1
:argloop
if "%~1"=="" goto argdone
if /I "%~1"=="--no-venv" set USE_VENV=0
if /I "%~1"=="--system" set USE_VENV=0
if /I "%~1"=="--debug" set CRISPZ_LOG_LEVEL=debug
if /I "%~1"=="--nvfp4" set CRISPZ_VENV=.venv-nvfp4
if /I "%~1"=="--no-nvfp4" set NVFP4_ASKED=1
shift
goto argloop
:argdone

REM The base Python
where py >nul 2>&1
if errorlevel 1 (
    set PYCMD=python
) else (
    py -3.10 -c "import sys" >nul 2>&1
    if errorlevel 1 ( set PYCMD=py ) else ( set PYCMD=py -3.10 )
)

REM Every Qwen-Image 2.1 checkpoint (NVFP4, FP8, BF16, INT8) runs from its own venv: ask when that venv exists and
REM nothing chose yet (run_nvfp4.bat, --nvfp4, --no-nvfp4). No answer = the venv of the last
REM checkpoint used: the app leaves cache\last_model_q21 when that was a 2.1 one.
if "!USE_VENV!"=="1" if not defined CRISPZ_VENV if not defined NVFP4_ASKED if exist ".venv-nvfp4\Scripts\python.exe" (
    set Q21DEF=N
    if exist "cache\last_model_q21" set Q21DEF=Y
    choice /C YN /T 10 /D !Q21DEF! /M "Use a Qwen-Image 2.1 checkpoint this time (NVFP4, FP8, BF16, INT8)? !Q21DEF! in 10 s, like last time"
    if !errorlevel!==1 set CRISPZ_VENV=.venv-nvfp4
)

set RUNPY=!PYCMD!
if "!USE_VENV!"=="1" if exist ".venv\Scripts\python.exe" set RUNPY=.venv\Scripts\python.exe
if "!USE_VENV!"=="1" if defined CRISPZ_VENV if exist "!CRISPZ_VENV!\Scripts\python.exe" set RUNPY=!CRISPZ_VENV!\Scripts\python.exe

REM ESRGAN_DIR: an existing variable wins, otherwise the sdlibs folder when it exists, otherwise the local one
if "%ESRGAN_DIR%"=="" (
    if exist "D:\Github\sdlibs\models\ESRGAN" (
        set ESRGAN_DIR=D:\Github\sdlibs\models\ESRGAN
    ) else (
        set ESRGAN_DIR=%~dp0upscale_models
    )
)

echo === crispz-qwen-edit - run ===
echo Python     = !RUNPY!
echo ESRGAN_DIR = !ESRGAN_DIR!
if defined CRISPZ_LOG_LEVEL echo Log level  = !CRISPZ_LOG_LEVEL!  (run.bat --debug)
echo.
echo --- Hardware detection ---
!RUNPY! _hw_check.py
echo.

echo --- Starting the Gradio UI ---
echo Open http://127.0.0.1:7860 in your browser
echo.
!RUNPY! app.py
endlocal
