@echo off
REM Launch Stock Market Prediction Web Interface

echo ================================================================================
echo STOCK MARKET PREDICTION - WEB INTERFACE
echo ================================================================================
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo [WARNING] Virtual environment not found
    echo [INFO] Using global Python installation
)

echo.
echo [INFO] Checking Flask installation...
python -c "import flask" 2>nul
if errorlevel 1 (
    echo [INFO] Installing Flask...
    pip install flask flask-cors
    if errorlevel 1 (
        echo [ERROR] Failed to install Flask
        pause
        exit /b 1
    )
)

echo.
echo ================================================================================
echo STARTING WEB SERVER
echo ================================================================================
echo.
echo The web interface will open at: http://localhost:5000
echo.
echo Features:
echo   - Dark theme UI
echo   - Stock search
echo   - Price predictions
echo   - Interactive charts
echo   - Technical indicators
echo.
echo Press Ctrl+C to stop the server
echo.
echo ================================================================================
echo.

REM Start the web application
python web_app.py

pause
