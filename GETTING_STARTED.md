# Getting Started - Stock Market Prediction System

## 🚀 Quick Setup & Run Guide

### Step 1: Navigate to Project Directory

```bash
cd C:\Users\Admin\Desktop\AI_Coded\stock_market_prediction
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate
```

You should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

```bash
# Upgrade pip first
python -m pip install --upgrade pip

# Install all requirements
pip install -r requirements.txt
```

**Note**: This will take a few minutes as it installs TensorFlow, PyTorch, and other libraries.

### Step 4: Run the Quick Start Example

```bash
python quick_start.py
```

This will:
- Fetch Apple (AAPL) stock data from 2020-2024
- Calculate technical indicators
- Engineer 50+ features
- Train a small LSTM model (5 epochs for demo)
- Show evaluation metrics

**Expected Output**:
```
================================================================================
STOCK MARKET PREDICTION SYSTEM - QUICK START EXAMPLE
================================================================================

1. Fetching data for AAPL...
   Date range: 2020-01-01 to 2024-12-31
   ✓ Fetched 1258 days of data

2. Calculating technical indicators...
   ✓ Added technical indicators

3. Engineering features...
   ✓ Created 50+ features

...

RESULTS
================================================================================
MSE            : 0.000123
RMSE           : 0.011090
MAE            : 0.008456
MAPE           : 2.34%
R2             : 0.856789
Directional Acc: 0.5789 (57.89%)
```

### Step 5: Run Full Training

```bash
python main.py --mode train
```

This runs the complete pipeline with default settings (AAPL, 2018-2024, 100 epochs).

**To customize**:

```bash
# Different stock
python main.py --mode train --ticker GOOGL

# Custom config
python main.py --mode train --config config/config.yaml
```

---

## 🎯 What Each Script Does

### `quick_start.py` - Fast Demo
- **Purpose**: Quick demonstration (5 epochs)
- **Time**: ~5-10 minutes
- **Best for**: Testing if everything works

### `main.py` - Full Training
- **Purpose**: Complete training pipeline (100 epochs)
- **Time**: ~30-60 minutes (depending on GPU)
- **Best for**: Actual model training

---

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

```yaml
data:
  ticker: "AAPL"           # Change stock ticker
  start_date: "2018-01-01" # Adjust date range
  lookback_window: 60      # Days to look back

models:
  lstm:
    architecture:
      layers: [128, 64, 32]  # Model size
    training:
      epochs: 100            # Training epochs
      batch_size: 32
```

---

## 🔧 Troubleshooting

### Issue: "No module named 'tensorflow'"

**Solution**:
```bash
pip install tensorflow
```

### Issue: "CUDA not found" or GPU errors

**Solution**: TensorFlow will automatically use CPU. To use GPU:
1. Install CUDA toolkit
2. Install cuDNN
3. Reinstall tensorflow-gpu

Or just use CPU (slower but works fine):
```python
# System will automatically detect and use CPU
```

### Issue: "News API key not found"

**Solution**: News sentiment is optional. The system will work without it.

To enable:
```bash
# Set environment variable
set NEWS_API_KEY=your_api_key_here

# Or edit config.yaml
data:
  news_api:
    enabled: false  # Set to true when you have key
```

### Issue: Memory errors

**Solution**: Reduce batch size in config:
```yaml
models:
  lstm:
    training:
      batch_size: 16  # Reduce from 32
```

---

## 📊 Expected Results

After training, you should see:

```
================================================================================
STEP 6: EVALUATION
================================================================================
Test RMSE: 0.015234
Test MAE: 0.011567
Test R²: 0.782345

================================================================================
TRAINING COMPLETE
================================================================================
```

**Good Results**:
- RMSE < 0.02
- R² > 0.7
- Directional Accuracy > 55%

---

## 📁 Output Files

After running, check these locations:

```
stock_market_prediction/
├── saved_models/
│   ├── lstm_best.h5           # Best model weights
│   ├── scaler_price.pkl       # Price scaler
│   └── scaler_technical.pkl   # Technical scaler
├── logs/
│   ├── main.log              # Main execution log
│   ├── training.log          # Training details
│   └── data.log              # Data fetching log
└── data/cache/
    └── AAPL_2018-01-01_2024-12-31.pkl  # Cached data
```

---

## 🎓 Next Steps After First Run

1. **Experiment with different stocks**:
   ```bash
   python main.py --mode train --ticker MSFT
   python main.py --mode train --ticker GOOGL
   ```

2. **Adjust hyperparameters** in `config/config.yaml`:
   - Increase epochs for better accuracy
   - Try bidirectional LSTM
   - Enable attention mechanism

3. **Add visualization** (coming soon):
   - Plot predictions vs actual
   - Show technical indicators
   - Display training history

4. **Implement backtesting** (coming soon):
   - Simulate trading strategy
   - Calculate returns
   - Analyze performance

---

## 💡 Tips for Best Results

1. **Use more data**: 5+ years recommended
2. **GPU acceleration**: Much faster training
3. **Experiment**: Try different hyperparameters
4. **Validate**: Always check on unseen test data
5. **Be patient**: Good models take time to train

---

## ⚠️ Important Reminders

- This is for **educational purposes only**
- **Not financial advice**
- Always validate predictions
- Never invest more than you can afford to lose
- Past performance ≠ future results

---

## 🆘 Need Help?

1. Check logs in `logs/` directory
2. Review error messages
3. Ensure all dependencies installed
4. Try `quick_start.py` first to verify setup

---

## 🎉 You're Ready!

Start with:
```bash
python quick_start.py
```

Then move to full training:
```bash
python main.py --mode train
```

Happy predicting! 📈
