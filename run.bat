@echo off
REM Stock Market Prediction System - Setup and Run Script
REM This script automates the setup and execution process

echo ================================================================================
echo STOCK MARKET PREDICTION SYSTEM - SETUP
echo ================================================================================
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment found
) else (
    echo [INFO] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [SUCCESS] Virtual environment created
)

echo.
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo.
echo [INFO] Checking if dependencies are installed...
python -c "import tensorflow" 2>nul
if errorlevel 1 (
    echo [INFO] Installing dependencies... (This may take 5-10 minutes)
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
    echo [SUCCESS] Dependencies installed
) else (
    echo [SUCCESS] Dependencies already installed
)

echo.
echo ================================================================================
echo SETUP COMPLETE!
echo ================================================================================
echo.
echo Choose an option:
echo   1. Run Quick Start Demo (5 epochs, ~5-10 minutes)
echo   2. Run Full Training (100 epochs, ~30-60 minutes)
echo   3. Exit
echo.

set /p choice="Enter your choice (1, 2, or 3): "

if "%choice%"=="1" (
    echo.
    echo [INFO] Running Quick Start Demo...
    echo.
    python quick_start.py
) else if "%choice%"=="2" (
    echo.
    echo [INFO] Running Full Training...
    echo.
    python main.py --mode train
) else if "%choice%"=="3" (
    echo.
    echo Exiting...
    exit /b 0
) else (
    echo.
    echo [ERROR] Invalid choice
)

echo.
echo ================================================================================
echo EXECUTION COMPLETE
echo ================================================================================
echo.
echo Check the following locations:
echo   - Logs: logs\
echo   - Models: saved_models\
echo   - Cache: data\cache\
echo.

pause
