
@echo off
title AutoSelect ML - Sales Prediction
cd /d "%~dp0"

echo ========================================
echo       AUTOSELECT ML
echo       Sales Prediction System
echo ========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python environment not found.
    echo Please set up the project first.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo ERROR: app.py not found.
    pause
    exit /b 1
)

echo Starting AutoSelect ML...
echo Your browser will open shortly.
echo Keep this window open while using the app.
echo.

".venv\Scripts\python.exe" -m streamlit run "%~dp0app.py"

echo.
echo AutoSelect ML has stopped.
pause
