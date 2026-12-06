@echo off
rem ------------------------------------------------------------------
rem  Opens the maximized Live Earth window.
rem
rem  Prefers a windowless Python so no console stays open.  Checks that
rem  numpy and Pillow are importable first, because pythonw would hide a
rem  missing-dependency error before the app can show its own dialog.
rem ------------------------------------------------------------------
setlocal
cd /d "%~dp0"

set "APP=live_earth.py"

if not exist "%APP%" (
    echo Could not find "%APP%" next to this file.
    pause
    exit /b 1
)

rem --- Python launcher with windowless mode --------------------------
py -3 -c "import tkinter, numpy, PIL" >nul 2>&1
if not errorlevel 1 (
    where pyw >nul 2>&1
    if not errorlevel 1 (
        start "" pyw -3 "%APP%"
        exit /b 0
    )
)

rem --- Plain Python installation -------------------------------------
python -c "import tkinter, numpy, PIL" >nul 2>&1
if not errorlevel 1 (
    where pythonw >nul 2>&1
    if not errorlevel 1 (
        start "" pythonw "%APP%"
        exit /b 0
    )
    python "%APP%"
    if errorlevel 1 pause
    exit /b 0
)

echo.
echo Live Earth needs Python 3 with Tkinter, numpy and Pillow.
echo.
echo Install the libraries from this folder with:
echo     python -m pip install -r requirements.txt
echo.
echo If Python itself is missing, get it from:
echo     https://www.python.org/downloads/
echo     (tick "Add python.exe to PATH" during installation)
echo.
pause
exit /b 1
