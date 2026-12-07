@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run Setup_Windows.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m scripts.evaluate_model %*
set "EVALUATION_EXIT_CODE=%ERRORLEVEL%"
if not "%EVALUATION_EXIT_CODE%"=="0" pause
exit /b %EVALUATION_EXIT_CODE%
