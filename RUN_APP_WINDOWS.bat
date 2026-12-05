@echo off
setlocal
cd /d "%~dp0"

if not exist .venv (
    echo Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 goto error
)

call .venv\Scripts\activate
if errorlevel 1 goto error

echo Installing required packages. The first installation may take a while because PyTorch is included.
python -m pip install --upgrade pip
if errorlevel 1 goto error
pip install -r requirements.txt
if errorlevel 1 goto error

echo Starting AirCast AI...
python -m streamlit run app.py
if errorlevel 1 goto error

goto end

:error
echo.
echo Something went wrong. Check that Python is installed and available as the 'python' command.
pause
:end
endlocal
