"""
Flask Web Application for Stock Market Prediction

A beautiful dark-themed web interface for stock predictions with search,
selection, and interactive charts.
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.data_fetcher import DataFetcher
from features.technical_indicators import TechnicalIndicators
from features.feature_engineer import FeatureEngineer
from preprocessing.data_cleaner import DataPreprocessor
from preprocessing.sequence_generator import SequenceGenerator
from models.lstm_model import LSTMModel
from config.logging_config import setup_logging, get_logger

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Setup logging
setup_logging()
logger = get_logger('api')

# Global variables for caching
model_cache = {}
data_cache = {}

# Popular stocks list - US Market
US_STOCKS = [
    {"symbol": "AAPL", "name": "Apple Inc.", "sector": "Technology", "market": "US"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "sector": "Technology", "market": "US"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "sector": "Technology", "market": "US"},
    {"symbol": "AMZN", "name": "Amazon.com Inc.", "sector": "Consumer Cyclical", "market": "US"},
    {"symbol": "TSLA", "name": "Tesla Inc.", "sector": "Automotive", "market": "US"},
    {"symbol": "META", "name": "Meta Platforms Inc.", "sector": "Technology", "market": "US"},
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "sector": "Technology", "market": "US"},
    {"symbol": "JPM", "name": "JPMorgan Chase & Co.", "sector": "Financial", "market": "US"},
    {"symbol": "V", "name": "Visa Inc.", "sector": "Financial", "market": "US"},
    {"symbol": "WMT", "name": "Walmart Inc.", "sector": "Retail", "market": "US"},
]

# Popular stocks list - Indian Market (NSE) - Top 50
INDIAN_STOCKS = [
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries Ltd.", "sector": "Energy", "market": "India"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "INFY.NS", "name": "Infosys Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "HINDUNILVR.NS", "name": "Hindustan Unilever Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "ITC.NS", "name": "ITC Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "sector": "Banking", "market": "India"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel Ltd.", "sector": "Telecom", "market": "India"},
    {"symbol": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "WIPRO.NS", "name": "Wipro Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "TATAMOTORS.NS", "name": "Tata Motors Ltd.", "sector": "Automotive", "market": "India"},
    {"symbol": "ADANIENT.NS", "name": "Adani Enterprises Ltd.", "sector": "Conglomerate", "market": "India"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki India Ltd.", "sector": "Automotive", "market": "India"},
    {"symbol": "TITAN.NS", "name": "Titan Company Ltd.", "sector": "Consumer Goods", "market": "India"},
    {"symbol": "AXISBANK.NS", "name": "Axis Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "LT.NS", "name": "Larsen & Toubro Ltd.", "sector": "Infrastructure", "market": "India"},
    {"symbol": "ASIANPAINT.NS", "name": "Asian Paints Ltd.", "sector": "Paints", "market": "India"},
    {"symbol": "HCLTECH.NS", "name": "HCL Technologies Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "BAJFINANCE.NS", "name": "Bajaj Finance Ltd.", "sector": "Finance", "market": "India"},
    {"symbol": "ULTRACEMCO.NS", "name": "UltraTech Cement Ltd.", "sector": "Cement", "market": "India"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Pharma", "market": "India"},
    {"symbol": "NESTLEIND.NS", "name": "Nestle India Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "TECHM.NS", "name": "Tech Mahindra Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "ONGC.NS", "name": "Oil and Natural Gas Corporation Ltd.", "sector": "Energy", "market": "India"},
    {"symbol": "POWERGRID.NS", "name": "Power Grid Corporation of India Ltd.", "sector": "Power", "market": "India"},
    {"symbol": "NTPC.NS", "name": "NTPC Ltd.", "sector": "Power", "market": "India"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel Ltd.", "sector": "Steel", "market": "India"},
    {"symbol": "BAJAJFINSV.NS", "name": "Bajaj Finserv Ltd.", "sector": "Finance", "market": "India"},
    {"symbol": "DIVISLAB.NS", "name": "Divi's Laboratories Ltd.", "sector": "Pharma", "market": "India"},
]

# Popular stocks list - BSE (Bombay Stock Exchange) - Top 50
BSE_STOCKS = [
    {"symbol": "RELIANCE.BO", "name": "Reliance Industries Ltd.", "sector": "Energy", "market": "India"},
    {"symbol": "TCS.BO", "name": "Tata Consultancy Services Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "HDFCBANK.BO", "name": "HDFC Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "INFY.BO", "name": "Infosys Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "ICICIBANK.BO", "name": "ICICI Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "HINDUNILVR.BO", "name": "Hindustan Unilever Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "ITC.BO", "name": "ITC Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "SBIN.BO", "name": "State Bank of India", "sector": "Banking", "market": "India"},
    {"symbol": "BHARTIARTL.BO", "name": "Bharti Airtel Ltd.", "sector": "Telecom", "market": "India"},
    {"symbol": "KOTAKBANK.BO", "name": "Kotak Mahindra Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "ATHERENER.BO", "name": "Ather Energy Ltd.", "sector": "EV/Automotive", "market": "India"},
    {"symbol": "WIPRO.BO", "name": "Wipro Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "TATAMOTORS.BO", "name": "Tata Motors Ltd.", "sector": "Automotive", "market": "India"},
    {"symbol": "ADANIENT.BO", "name": "Adani Enterprises Ltd.", "sector": "Conglomerate", "market": "India"},
    {"symbol": "MARUTI.BO", "name": "Maruti Suzuki India Ltd.", "sector": "Automotive", "market": "India"},
    {"symbol": "TITAN.BO", "name": "Titan Company Ltd.", "sector": "Consumer Goods", "market": "India"},
    {"symbol": "AXISBANK.BO", "name": "Axis Bank Ltd.", "sector": "Banking", "market": "India"},
    {"symbol": "LT.BO", "name": "Larsen & Toubro Ltd.", "sector": "Infrastructure", "market": "India"},
    {"symbol": "ASIANPAINT.BO", "name": "Asian Paints Ltd.", "sector": "Paints", "market": "India"},
    {"symbol": "HCLTECH.BO", "name": "HCL Technologies Ltd.", "sector": "IT", "market": "India"},
    {"symbol": "BAJFINANCE.BO", "name": "Bajaj Finance Ltd.", "sector": "Finance", "market": "India"},
    {"symbol": "ULTRACEMCO.BO", "name": "UltraTech Cement Ltd.", "sector": "Cement", "market": "India"},
    {"symbol": "SUNPHARMA.BO", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Pharma", "market": "India"},
    {"symbol": "NESTLEIND.BO", "name": "Nestle India Ltd.", "sector": "FMCG", "market": "India"},
    {"symbol": "TECHM.BO", "name": "Tech Mahindra Ltd.", "sector": "IT", "market": "India"},
]

# Cryptocurrencies
CRYPTO_STOCKS = [
    {"symbol": "BTC-USD", "name": "Bitcoin", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "ETH-USD", "name": "Ethereum", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "BNB-USD", "name": "Binance Coin", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "XRP-USD", "name": "Ripple", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "ADA-USD", "name": "Cardano", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "SOL-USD", "name": "Solana", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "DOGE-USD", "name": "Dogecoin", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "DOT-USD", "name": "Polkadot", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "MATIC-USD", "name": "Polygon", "sector": "Cryptocurrency", "market": "Crypto"},
    {"symbol": "AVAX-USD", "name": "Avalanche", "sector": "Cryptocurrency", "market": "Crypto"},
]

# Combined list
POPULAR_STOCKS = US_STOCKS + INDIAN_STOCKS + BSE_STOCKS + CRYPTO_STOCKS


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/search', methods=['GET'])
def search_stocks():
    """
    Search for stocks by symbol or name.
    """
    query = request.args.get('q', '').upper()
    
    if not query:
        # Return categorized popular stocks
        return jsonify({
            "us_stocks": US_STOCKS[:8],
            "nse_stocks": INDIAN_STOCKS[:10],
            "bse_stocks": BSE_STOCKS[:10],
            "crypto_stocks": CRYPTO_STOCKS[:8]
        })
    
    # Filter stocks
    results = [
        stock for stock in POPULAR_STOCKS
        if query in stock['symbol'] or query.lower() in stock['name'].lower()
    ]
    
    return jsonify({"results": results})


@app.route('/api/predict/<ticker>', methods=['GET'])
def predict_stock(ticker):
    """
    Get prediction for a specific stock.
    """
    try:
        ticker = ticker.upper()
        logger.info(f"Prediction request for {ticker}")
        
        # Fetch data
        fetcher = DataFetcher()
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')  # 2 years
        
        data = fetcher.fetch_stock_data(ticker, start_date, end_date)
        
        if data.empty:
            return jsonify({"error": f"No data found for {ticker}"}), 404
        
        # Calculate indicators
        ti = TechnicalIndicators()
        data = ti.calculate_all_indicators(data)
        
        # Engineer features
        fe = FeatureEngineer()
        data = fe.create_all_features(data)
        data = fe.create_target_variable(data, target_type='regression', horizon=1)
        
        feature_cols = fe.get_feature_names(data)
        
        # Preprocess
        preprocessor = DataPreprocessor()
        data_processed = preprocessor.preprocess(data, feature_cols, fit=True)
        
        # Get recent data for prediction
        recent_data = data_processed.tail(60)
        
        # Prepare response
        current_price = float(data['close'].iloc[-1])
        
        # Simple prediction (using last price + trend)
        # In production, you'd load the trained model here
        price_change = data['close'].pct_change().tail(10).mean()
        predicted_price = current_price * (1 + price_change)
        
        # Historical data for chart
        historical = data.tail(90)[['date', 'close', 'SMA_20', 'SMA_50']].copy()
        historical['date'] = historical['date'].astype(str)
        
        # Technical indicators
        latest = data.iloc[-1]
        
        response = {
            "ticker": ticker,
            "current_price": round(current_price, 2),
            "predicted_price": round(predicted_price, 2),
            "change_percent": round((predicted_price - current_price) / current_price * 100, 2),
            "confidence": 0.75,  # Placeholder
            "last_updated": datetime.now().isoformat(),
            "historical_data": historical.to_dict('records'),
            "technical_indicators": {
                "RSI": round(float(latest.get('RSI', 50)), 2),
                "MACD": round(float(latest.get('MACD', 0)), 4),
                "SMA_20": round(float(latest.get('SMA_20', current_price)), 2),
                "SMA_50": round(float(latest.get('SMA_50', current_price)), 2),
                "Volume": int(latest.get('volume', 0)),
            },
            "prediction_range": {
                "low": round(predicted_price * 0.95, 2),
                "high": round(predicted_price * 1.05, 2)
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error predicting {ticker}: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/stats/<ticker>', methods=['GET'])
def get_stats(ticker):
    """
    Get detailed statistics for a stock.
    """
    try:
        ticker = ticker.upper()
        
        fetcher = DataFetcher()
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        
        data = fetcher.fetch_stock_data(ticker, start_date, end_date)
        
        if data.empty:
            return jsonify({"error": f"No data found for {ticker}"}), 404
        
        # Calculate statistics
        current_price = float(data['close'].iloc[-1])
        year_high = float(data['high'].max())
        year_low = float(data['low'].min())
        avg_volume = int(data['volume'].mean())
        
        # Price changes
        day_change = float(data['close'].pct_change().iloc[-1] * 100)
        week_change = float(data['close'].pct_change(5).iloc[-1] * 100)
        month_change = float(data['close'].pct_change(20).iloc[-1] * 100)
        
        stats = {
            "ticker": ticker,
            "current_price": round(current_price, 2),
            "year_high": round(year_high, 2),
            "year_low": round(year_low, 2),
            "avg_volume": avg_volume,
            "day_change": round(day_change, 2),
            "week_change": round(week_change, 2),
            "month_change": round(month_change, 2),
        }
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error getting stats for {ticker}: {str(e)}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("=" * 80)
    print("STOCK MARKET PREDICTION - WEB INTERFACE")
    print("=" * 80)
    print()
    print("Starting server...")
    print("Open your browser and go to: http://localhost:5000")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 80)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
