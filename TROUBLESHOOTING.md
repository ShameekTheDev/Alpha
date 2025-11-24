# TROUBLESHOOTING GUIDE - Installation Issues

## Common Installation Errors and Solutions

### Error: "Failed to install dependencies"

This usually happens due to package conflicts or missing system dependencies.

---

## ✅ SOLUTION 1: Use the Step-by-Step Installer (RECOMMENDED)

**Double-click**: `install.bat`

This script installs packages one by one and handles errors gracefully.

---

## ✅ SOLUTION 2: Manual Installation

Open PowerShell/Command Prompt in the project directory:

```bash
# Navigate to project
cd C:\Users\Admin\Desktop\AI_Coded\stock_market_prediction

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate

# Upgrade pip
python -m pip install --upgrade pip

# Install packages step by step
pip install numpy pandas scikit-learn
pip install tensorflow keras
pip install yfinance requests beautifulsoup4 lxml
pip install pandas-ta matplotlib seaborn plotly
pip install statsmodels pmdarima
pip install pyyaml python-dotenv tqdm joblib pytest
```

---

## ✅ SOLUTION 3: Use Minimal Requirements

Install only essential packages:

```bash
pip install -r requirements-minimal.txt
```

This installs core functionality without optional features.

---

## Specific Error Solutions

### Error: "Could not find a version that satisfies the requirement tensorflow"

**Solution**: Install TensorFlow separately
```bash
pip install tensorflow
# OR for CPU-only version
pip install tensorflow-cpu
```

### Error: "Microsoft Visual C++ 14.0 or greater is required"

**Solution**: Install Microsoft C++ Build Tools
1. Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. Install "Desktop development with C++"
3. Restart and try again

### Error: "No module named 'transformers'" or "No module named 'torch'"

**Solution**: These are OPTIONAL for FinBERT sentiment analysis
- The system will work WITHOUT them using simple sentiment analysis
- To install later: `pip install transformers torch`

### Error: "Failed building wheel for pandas-ta"

**Solution**: Skip pandas-ta or install from source
```bash
# Skip it (technical indicators will still work)
# OR install from git
pip install git+https://github.com/twopirllc/pandas-ta
```

---

## Verify Installation

After installation, test with:

```bash
python -c "import numpy, pandas, sklearn, tensorflow; print('Core packages OK')"
python -c "import yfinance, matplotlib; print('Data and viz OK')"
```

---

## Run Without Full Installation

You can run with minimal packages:

1. Install only: `numpy pandas scikit-learn tensorflow yfinance matplotlib`
2. Disable sentiment analysis in `config/config.yaml`:
   ```yaml
   features:
     sentiment:
       enabled: false
   ```
3. Run: `python quick_start.py`

---

## Still Having Issues?

### Check Python Version
```bash
python --version
```
Should be Python 3.8 or higher

### Check pip
```bash
pip --version
```

### Clear pip cache
```bash
pip cache purge
```

### Use conda (alternative)
```bash
conda create -n stock_pred python=3.9
conda activate stock_pred
pip install -r requirements-minimal.txt
```

---

## Package Installation Order (if doing manually)

1. **Core**: numpy, pandas, scikit-learn
2. **Deep Learning**: tensorflow, keras
3. **Data**: yfinance, requests, beautifulsoup4
4. **Visualization**: matplotlib, seaborn, plotly
5. **Time Series**: statsmodels, pmdarima
6. **Utilities**: pyyaml, tqdm, joblib
7. **Optional**: transformers, torch (for FinBERT)

---

## Minimal Working Setup

To get started quickly with minimal packages:

```bash
pip install numpy pandas tensorflow yfinance matplotlib pyyaml
```

Then run with sentiment disabled:
```bash
python quick_start.py
```

---

## Contact

If you continue to have issues:
1. Check the error message carefully
2. Google the specific error
3. Try installing packages individually
4. Use `requirements-minimal.txt` instead

Most issues are resolved by installing packages one at a time!
