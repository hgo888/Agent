@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul

echo ============================================
echo   Travel RAG - Web UI
echo ============================================
echo.

set "PY=%~dp0.venv312\Scripts\python.exe"

if not exist "%PY%" (
    echo [FAIL] Python env .venv312 not found.
    echo        Run bootstrap.bat first.
    pause
    exit /b 1
)

if not exist "%~dp0web\dist\index.html" (
    echo [FAIL] Frontend bundle not found.
    echo        Run these commands once:
    echo            cd web
    echo            npm install
    echo            npm run build
    pause
    exit /b 1
)

echo [..] Server:  http://127.0.0.1:8000
echo [..] First load takes about 10 seconds (knowledge base warm-up).
echo [..] Press CTRL+C to stop.
echo.

start "" cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:8000"

"%PY%" -m uvicorn server:app --host 127.0.0.1 --port 8000

echo.
echo Server stopped.
pause
