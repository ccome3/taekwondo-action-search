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
".venv\Scripts\python.exe" -m scripts.analyze_video %*
set "ANALYZE_EXIT_CODE=%ERRORLEVEL%"
if not "%ANALYZE_EXIT_CODE%"=="0" pause
exit /b %ANALYZE_EXIT_CODE%
