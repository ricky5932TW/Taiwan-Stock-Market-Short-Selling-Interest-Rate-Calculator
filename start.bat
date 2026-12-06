@echo off
setlocal
chcp 65001 >nul
title 股票出借利息計算機 - 本地即時推論系統 v1 (關閉視窗即停止伺服器)

cd /d "%~dp0"

set "PORT=4174"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo [SBL Calculator] Starting local inference server on http://127.0.0.1:%PORT%/ ...
start /b cmd /c "timeout /t 2 /nobreak >nul & start "" "http://127.0.0.1:%PORT%/""
"%PYTHON_EXE%" "%~dp0server.py" --port %PORT% %*

if errorlevel 1 (
    echo.
    echo [SBL Calculator] Server exited with an error. See log above.
    pause
)
endlocal
