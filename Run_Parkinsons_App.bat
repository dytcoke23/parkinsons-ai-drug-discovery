@echo off
setlocal
title Parkinsons AI Drug Discovery App

cd /d "%~dp0"

python -m streamlit run src\app.py --server.port=8501 --browser.gatherUsageStats=false
if errorlevel 1 (
    echo.
    echo App failed to start. Install dependencies first:
    echo python -m pip install -r requirements.txt
    echo.
    pause
)
exit /b 0
