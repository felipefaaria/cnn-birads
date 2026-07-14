@echo off
REM ======================================================
REM  G32 — Launcher com ambiente Python 3.10 + TF 2.10
REM  Para suporte a GPU no Windows (RTX 2060)
REM ======================================================

set "SCRIPT_DIR=%~dp0"
set "VENV=%SCRIPT_DIR%venv\Scripts\python.exe"
set "APP=%SCRIPT_DIR%G32.py"

if not exist "%VENV%" (
    echo [ERRO] Ambiente venv nao encontrado.
    echo Execute primeiro: python3.10 -m venv venv
    echo E depois: venv\Scripts\pip install tensorflow==2.10.0 ...
    pause
    exit /b 1
)

echo [G32] Iniciando com Python 3.10 + TensorFlow 2.10...
"%VENV%" "%APP%"
pause
