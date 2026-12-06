@echo off
REM ============================================================
REM  multimodel_RAG - rebuild environment from scratch
REM  Steps: locate Python 3.12 -> venv -> install -> patch -> selfcheck
REM  NOTE: keep this file ASCII-only. CMD parses .bat with the OEM
REM  codepage, so UTF-8 Chinese here breaks command parsing.
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   multimodel_RAG - rebuild environment
echo ============================================================
echo.

REM ---------- 1. locate Python 3.12 ----------
set "PYEXE="
if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" set "PYEXE=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
if not defined PYEXE if exist "C:\Python312\python.exe" set "PYEXE=C:\Python312\python.exe"
if not defined PYEXE if exist "C:\Program Files\Python312\python.exe" set "PYEXE=C:\Program Files\Python312\python.exe"

if not defined PYEXE (
    where py >nul 2>nul
    if not errorlevel 1 (
        for /f "usebackq delims=" %%V in (`py -3.12 -c "import sys;print(sys.executable)"`) do set "PYEXE=%%V"
    )
)

if not defined PYEXE (
    echo [FAIL] Python 3.12 not found.
    echo        Install from https://www.python.org/downloads/release/python-31210/
    echo        Tick "Add python.exe to PATH" during setup, then run this again.
    goto :fail
)

echo [OK] Python: %PYEXE%
REM Do NOT capture this via for /f: a command starting with a quoted path
REM breaks for /f parsing in CMD. Print directly instead.
"%PYEXE%" -c "import sys;print('     Version:', sys.version.split()[0])"
echo.

REM ---------- 2. create venv ----------
if exist ".venv312\Scripts\python.exe" (
    echo [--] .venv312 already exists, skip creation
    echo      Delete that folder first if you want a clean rebuild
) else (
    echo [..] Creating .venv312 ...
    "%PYEXE%" -m venv .venv312
    if errorlevel 1 goto :fail
    echo [OK] venv created
)
echo.

set "VPY=.venv312\Scripts\python.exe"

REM ---------- 3. install dependencies ----------
REM pip self-upgrade on Windows can leave a mixed install ("~ip" leftovers) and
REM break pip entirely, so we never upgrade it. We only repair it if broken.
"%VPY%" -m pip --version >nul 2>nul
if errorlevel 1 (
    echo [..] pip looks broken, repairing via ensurepip ...
    "%VPY%" -m ensurepip --default-pip
    if errorlevel 1 goto :fail
)
echo [..] pip is available:
"%VPY%" -m pip --version
echo.
echo [..] Installing 185 pinned packages from requirements.lock.txt
echo      Mirror: tsinghua. Takes 5-15 min. Do NOT close this window.
echo.
"%VPY%" -m pip install -r requirements.lock.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --progress-bar off --timeout 60
if errorlevel 1 goto :fail
echo.
echo [OK] Dependencies installed
echo.

REM ---------- 4. apply graphrag patch ----------
echo [..] Applying graphrag DeepSeek compatibility patch ...
"%VPY%" patches\apply_patches.py
if errorlevel 1 goto :fail
echo.

REM ---------- 5. selfcheck ----------
echo [..] Running environment selfcheck ...
"%VPY%" -X utf8 scripts\selfcheck.py
if errorlevel 1 (
    echo.
    echo [WARN] Selfcheck reported failures, see FAIL lines above
    goto :done
)

echo.
echo ============================================================
echo   Environment ready. How to start:
echo     1) Double-click run.bat
echo     2) Or run: .venv312\Scripts\python.exe System_Agent.py
echo ============================================================
goto :done

:fail
echo.
echo [ERROR] Build aborted. Copy the error above and report it.

:done
echo.
pause
endlocal
