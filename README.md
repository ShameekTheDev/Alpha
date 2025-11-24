# Stock Market Prediction System

A comprehensive machine learning system for forecasting stock price movements using historical data, technical indicators, and news sentiment analysis.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ⚠️ Disclaimer

**This system is for educational and research purposes only.** Stock market prediction is inherently uncertain, and past performance does not guarantee future results. This should **NOT** be considered financial advice. Always consult with qualified financial advisors before making investment decisions.

## 🌟 Features

### Data Collection & Processing
- **Historical Stock Data**: Fetches 5+ years of OHLCV data using yfinance
- **News Sentiment Analysis**: Scrapes financial news and analyzes sentiment using FinBERT
- **Technical Indicators**: 15+ indicators including SMA, EMA, RSI, MACD, Bollinger Bands, Stochastic, OBV, ATR, ADX
- **Feature Engineering**: 50+ engineered features including lag features, rolling statistics, volatility measures, and temporal patterns

### Machine Learning Models
- **LSTM (Long Short-Term Memory)**: Multi-layer architecture with dropout and optional bidirectional/attention mechanisms
- **GRU (Gated Recurrent Unit)**: Faster alternative to LSTM
- **ARIMA/SARIMA**: Statistical time-series forecasting
- **XGBoost**: Gradient boosting for tabular features
- **Ensemble Methods**: Weighted averaging and stacking of multiple models

### Evaluation & Visualization
- **Comprehensive Metrics**: RMSE, MAE, MAPE, R², Directional Accuracy
- **Trading Metrics**: Sharpe Ratio, Maximum Drawdown, Cumulative Returns
- **Backtesting Framework**: Simulate real trading scenarios
- **Interactive Visualizations**: Plotly-based charts and dashboards

## 📋 Requirements

- Python 3.8 or higher
- TensorFlow 2.10+
- See `requirements.txt` for full list of dependencies

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd stock_market_prediction

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit `config/config.yaml` to customize:
- Stock ticker symbol
- Date range
- Model hyperparameters
- Feature selection
- API keys (optional, for News API)

```yaml
data:
  ticker: "AAPL"
  start_date: "2018-01-01"
  end_date: "2024-12-31"
  lookback_window: 60
```

### 3. Training

```bash
# Train model with default configuration
python main.py --mode train

# Train with custom config
python main.py --mode train --config config/custom_config.yaml

# Override ticker
python main.py --mode train --ticker GOOGL
```

### 4. Prediction

```bash
# Make predictions (coming soon)
python main.py --mode predict --ticker AAPL
```

### 5. Backtesting

```bash
# Run backtesting (coming soon)
python main.py --mode backtest --ticker AAPL
```

## 📁 Project Structure

```
stock_market_prediction/
├── config/
│   ├── config.yaml              # Main configuration file
│   └── logging_config.py        # Logging setup
├── data/
│   ├── data_fetcher.py          # Historical data collection
│   ├── news_scraper.py          # News scraping
│   └── cache/                   # Cached data
├── features/
│   ├── technical_indicators.py  # Technical analysis
│   ├── sentiment_analyzer.py    # News sentiment analysis
│   └── feature_engineer.py      # Feature engineering
├── preprocessing/
│   ├── data_cleaner.py          # Data cleaning & scaling
│   └── sequence_generator.py    # Time-series sequences
├── models/
│   ├── lstm_model.py            # LSTM implementation
│   ├── gru_model.py             # GRU implementation (TODO)
│   ├── arima_model.py           # ARIMA implementation (TODO)
│   ├── xgboost_model.py         # XGBoost implementation (TODO)
│   └── ensemble_model.py        # Ensemble methods (TODO)
├── training/
│   └── trainer.py               # Training pipeline (TODO)
├── evaluation/
│   ├── metrics.py               # Evaluation metrics (TODO)
│   └── backtester.py            # Backtesting (TODO)
├── visualization/
│   └── plots.py                 # Visualization tools (TODO)
├── notebooks/
│   └── *.ipynb                  # Jupyter notebooks (TODO)
├── tests/
│   └── test_*.py                # Unit tests (TODO)
├── saved_models/                # Trained models
├── logs/                        # Log files
├── main.py                      # Main execution script
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## 🔧 Configuration

### Key Configuration Options

#### Data Configuration
```yaml
data:
  ticker: "AAPL"                 # Stock ticker
  start_date: "2018-01-01"       # Start date
  end_date: "2024-12-31"         # End date
  lookback_window: 60            # Days to look back
  prediction_horizon: 1          # Days to predict ahead
```

#### Model Configuration
```yaml
models:
  lstm:
    enabled: true
    architecture:
      layers: [128, 64, 32]      # LSTM layer sizes
      dropout: 0.2               # Dropout rate
      bidirectional: false       # Use bidirectional LSTM
      attention: false           # Use attention mechanism
    training:
      learning_rate: 0.001
      batch_size: 32
      epochs: 100
```

#### Feature Configuration
```yaml
features:
  technical_indicators:
    moving_averages:
      sma: [10, 20, 50, 200]
      ema: [10, 20, 50]
    rsi:
      period: 14
  sentiment:
    enabled: true
    model: "ProsusAI/finbert"
```

## 📊 Technical Indicators

The system calculates the following technical indicators:

### Trend Indicators
- **SMA** (Simple Moving Average): 10, 20, 50, 200-day
- **EMA** (Exponential Moving Average): 10, 20, 50-day
- **MACD** (Moving Average Convergence Divergence)
- **ADX** (Average Directional Index)

### Momentum Indicators
- **RSI** (Relative Strength Index)
- **Stochastic Oscillator** (%K and %D)
- **Rate of Change**

### Volatility Indicators
- **Bollinger Bands** (Upper, Middle, Lower)
- **ATR** (Average True Range)
- **Historical Volatility**

### Volume Indicators
- **OBV** (On-Balance Volume)
- **Volume Rate of Change**
- **Volume Moving Averages**

## 🤖 Model Architecture

### LSTM Model

```
Input Layer (60 timesteps, N features)
    ↓
LSTM Layer 1 (128 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
LSTM Layer 2 (64 units, return_sequences=True)
    ↓
Dropout (0.2)
    ↓
LSTM Layer 3 (32 units)
    ↓
Dropout (0.2)
    ↓
Dense Layer (16 units, ReLU)
    ↓
Output Layer (1 unit - price prediction)
```

**Features**:
- Configurable number of layers and units
- Dropout for regularization
- Optional bidirectional processing
- Optional attention mechanism
- Early stopping and learning rate scheduling

## 📈 Performance Metrics

### Regression Metrics
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R²** (R-squared Score)

### Classification Metrics (for directional prediction)
- **Directional Accuracy**
- **Precision, Recall, F1-Score**
- **Confusion Matrix**

### Trading Metrics
- **Sharpe Ratio**
- **Maximum Drawdown**
- **Cumulative Returns**
- **Win Rate**

## 🎯 Performance Targets

- **Directional Accuracy**: > 55-60% (above random)
- **MAPE**: < 5% for 1-day predictions
- **R² Score**: > 0.7 on validation set
- **Sharpe Ratio**: > 1.0 in backtesting

## 🔬 Advanced Features

### Sentiment Analysis
- Uses FinBERT (Financial BERT) for news sentiment
- Aggregates daily sentiment scores
- Fallback to rule-based sentiment if model unavailable

### Feature Engineering
- **Lag Features**: Previous 1, 2, 3, 5, 10 days
- **Rolling Statistics**: Mean, std, min, max over various windows
- **Volatility Measures**: Intraday range, gaps, historical volatility
- **Temporal Features**: Day of week, month, quarter effects
- **Price Patterns**: Candlestick patterns, distance from MAs

### Data Preprocessing
- **Missing Value Handling**: Forward-fill, interpolation
- **Outlier Detection**: IQR and Z-score methods
- **Feature Scaling**: MinMaxScaler for prices, StandardScaler for indicators
- **Time-Series Aware Splitting**: No data leakage

## 📝 Usage Examples

### Basic Training

```python
from main import main
import argparse

args = argparse.Namespace(
    config='config/config.yaml',
    mode='train',
    ticker='AAPL'
)

main(args)
```

### Custom Model Training

```python
from models.lstm_model import LSTMModel
import numpy as np

# Create model
config = {
    'architecture': {
        'layers': [256, 128, 64],
        'dropout': 0.3,
        'bidirectional': True
    },
    'training': {
        'learning_rate': 0.0005,
        'batch_size': 64,
        'epochs': 150
    }
}

lstm = LSTMModel(config=config)
lstm.build_model(input_shape=(60, 50))

# Train
history = lstm.train(X_train, y_train, X_val, y_val)
```

### Fetch Data

```python
from data.data_fetcher import DataFetcher

fetcher = DataFetcher()
data = fetcher.fetch_stock_data(
    ticker="AAPL",
    start_date="2020-01-01",
    end_date="2024-12-31"
)
```

### Calculate Indicators

```python
from features.technical_indicators import TechnicalIndicators

ti = TechnicalIndicators()
data_with_indicators = ti.calculate_all_indicators(data)
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=stock_market_prediction --cov-report=html
```

## 📚 Dependencies

### Core Libraries
- `numpy`, `pandas`, `scikit-learn`

### Deep Learning
- `tensorflow`, `keras`

### Time Series
- `statsmodels`, `pmdarima`

### NLP & Sentiment
- `transformers`, `torch`

### Data Fetching
- `yfinance`, `requests`, `beautifulsoup4`

### Visualization
- `matplotlib`, `seaborn`, `plotly`

See `requirements.txt` for complete list with versions.

## 🔐 API Keys (Optional)

For news sentiment analysis, you can optionally use News API:

1. Get a free API key from [newsapi.org](https://newsapi.org/)
2. Set environment variable:
   ```bash
   export NEWS_API_KEY="your_api_key_here"
   ```
3. Enable in config:
   ```yaml
   data:
     news_api:
       enabled: true
   ```

## 🐛 Troubleshooting

### Common Issues

**Issue**: CUDA/GPU not detected
```bash
# Check TensorFlow GPU support
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

**Issue**: Memory errors during training
- Reduce `batch_size` in config
- Reduce `lookback_window`
- Use fewer features

**Issue**: FinBERT model download fails
- Check internet connection
- Sentiment analysis will fall back to rule-based method

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **FinBERT**: ProsusAI for the financial sentiment model
- **yfinance**: For easy access to Yahoo Finance data
- **TensorFlow/Keras**: For deep learning framework

## 📞 Contact

For questions or issues, please open an issue on GitHub.

## 🔮 Future Enhancements

- [ ] Multi-stock portfolio optimization
- [ ] Real-time prediction API
- [ ] Web dashboard for visualization
- [ ] More model architectures (Transformer, Prophet)
- [ ] Automated hyperparameter tuning
- [ ] Integration with trading platforms
- [ ] Mobile app for predictions

## 📖 References

- [LSTM Networks](https://www.bioinf.jku.at/publications/older/2604.pdf)
- [FinBERT Paper](https://arxiv.org/abs/1908.10063)
- [Technical Analysis](https://www.investopedia.com/terms/t/technicalanalysis.asp)

---

**Remember**: This is an educational project. Never invest money you can't afford to lose, and always do your own research before making investment decisions.
