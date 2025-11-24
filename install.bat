@echo off
REM Step-by-step installation script with error handling

echo ================================================================================
echo STOCK MARKET PREDICTION - STEP-BY-STEP INSTALLATION
echo ================================================================================
echo.

REM Step 1: Check Python
echo [STEP 1/5] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found! Please install Python 3.8 or higher.
    pause
    exit /b 1
)
python --version
echo [SUCCESS] Python found
echo.

REM Step 2: Create virtual environment
echo [STEP 2/5] Creating virtual environment...
if exist "venv" (
    echo [INFO] Virtual environment already exists
) else (
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [SUCCESS] Virtual environment created
)
echo.

REM Step 3: Activate virtual environment
echo [STEP 3/5] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment
    pause
    exit /b 1
)
echo [SUCCESS] Virtual environment activated
echo.

REM Step 4: Upgrade pip
echo [STEP 4/5] Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARNING] Pip upgrade failed, continuing anyway...
)
echo.

REM Step 5: Install packages one by one
echo [STEP 5/5] Installing packages (this may take 10-15 minutes)...
echo.

echo Installing core packages...
pip install numpy pandas scikit-learn
if errorlevel 1 (
    echo [ERROR] Failed to install core packages
    pause
    exit /b 1
)
echo [SUCCESS] Core packages installed
echo.

echo Installing TensorFlow (this is the largest package)...
pip install tensorflow keras
if errorlevel 1 (
    echo [ERROR] Failed to install TensorFlow
    echo [INFO] Trying alternative installation...
    pip install tensorflow-cpu keras
    if errorlevel 1 (
        echo [ERROR] TensorFlow installation failed
        echo [INFO] You can continue without TensorFlow, but LSTM model won't work
        pause
    )
)
echo [SUCCESS] TensorFlow installed
echo.

echo Installing data fetching packages...
pip install yfinance requests beautifulsoup4 lxml
if errorlevel 1 (
    echo [ERROR] Failed to install data packages
    pause
    exit /b 1
)
echo [SUCCESS] Data packages installed
echo.

echo Installing analysis packages...
pip install pandas-ta matplotlib seaborn plotly
if errorlevel 1 (
    echo [ERROR] Failed to install analysis packages
    pause
    exit /b 1
)
echo [SUCCESS] Analysis packages installed
echo.

echo Installing time series packages...
pip install statsmodels pmdarima
if errorlevel 1 (
    echo [WARNING] Time series packages failed, continuing...
)
echo.

echo Installing utilities...
pip install pyyaml python-dotenv tqdm joblib pytest
if errorlevel 1 (
    echo [WARNING] Some utilities failed, continuing...
)
echo.

echo ================================================================================
echo INSTALLATION COMPLETE!
echo ================================================================================
echo.
echo Core packages installed successfully.
echo.
echo Optional: To install advanced features (FinBERT sentiment analysis), run:
echo   pip install -r requirements-optional.txt
echo.
echo To test the installation, run:
echo   python quick_start.py
echo.

pause
