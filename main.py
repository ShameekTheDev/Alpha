"""
Main Execution Script for Stock Market Prediction System

This script orchestrates the entire pipeline from data fetching to model training and evaluation.
"""

import argparse
import yaml
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.logging_config import setup_logging, get_logger
from data.data_fetcher import DataFetcher
from data.news_scraper import NewsScraper
from features.technical_indicators import TechnicalIndicators
from features.sentiment_analyzer import SentimentAnalyzer
from features.feature_engineer import FeatureEngineer
from preprocessing.data_cleaner import DataPreprocessor
from preprocessing.sequence_generator import SequenceGenerator
from models.lstm_model import LSTMModel

logger = get_logger('main')


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def fetch_and_prepare_data(config: dict):
    """
    Fetch and prepare all data.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Prepared DataFrame with all features
    """
    logger.info("=" * 80)
    logger.info("STEP 1: DATA COLLECTION")
    logger.info("=" * 80)
    
    # Fetch stock data
    fetcher = DataFetcher(cache_dir=config['paths']['data_cache'])
    stock_data = fetcher.fetch_stock_data(
        ticker=config['data']['ticker'],
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date']
    )
    
    logger.info(f"Fetched {len(stock_data)} days of stock data")
    
    # Fetch news data (if enabled)
    if config['features']['sentiment']['enabled'] and config['data']['news_api']['enabled']:
        logger.info("Fetching news data...")
        scraper = NewsScraper()
        news_data = scraper.fetch_news(
            ticker=config['data']['ticker'],
            start_date=config['data']['start_date'],
            end_date=config['data']['end_date'],
            max_articles_per_day=config['data']['news_api']['max_articles_per_day']
        )
        
        if not news_data.empty:
            # Analyze sentiment
            logger.info("Analyzing sentiment...")
            analyzer = SentimentAnalyzer(
                model_name=config['features']['sentiment']['model']
            )
            news_with_sentiment = analyzer.analyze_news(news_data)
            daily_sentiment = analyzer.aggregate_daily_sentiment(news_with_sentiment)
            
            # Merge with stock data
            stock_data['date'] = pd.to_datetime(stock_data['date'])
            daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])
            stock_data = stock_data.merge(daily_sentiment, on='date', how='left')
            
            logger.info(f"Added sentiment data for {len(daily_sentiment)} days")
    
    logger.info("=" * 80)
    logger.info("STEP 2: FEATURE ENGINEERING")
    logger.info("=" * 80)
    
    # Calculate technical indicators
    logger.info("Calculating technical indicators...")
    ti = TechnicalIndicators(config=config['features']['technical_indicators'])
    stock_data = ti.calculate_all_indicators(stock_data)
    
    # Engineer features
    logger.info("Engineering features...")
    fe = FeatureEngineer(config=config['features']['engineered'])
    stock_data = fe.create_all_features(stock_data)
    
    # Create target variable
    stock_data = fe.create_target_variable(
        stock_data,
        target_type='regression',
        horizon=config['data']['prediction_horizon']
    )
    
    logger.info(f"Total features created: {len(stock_data.columns)}")
    
    return stock_data, fe


def preprocess_data(data, feature_cols, config):
    """
    Preprocess data for modeling.
    
    Args:
        data: DataFrame with features
        feature_cols: List of feature column names
        config: Configuration dictionary
        
    Returns:
        Preprocessed data and preprocessor
    """
    logger.info("=" * 80)
    logger.info("STEP 3: DATA PREPROCESSING")
    logger.info("=" * 80)
    
    preprocessor = DataPreprocessor(config=config['preprocessing'])
    data_processed = preprocessor.preprocess(data, feature_cols, fit=True)
    
    # Save scalers
    preprocessor.save_scalers(config['paths']['models'])
    
    return data_processed, preprocessor


def create_sequences(data, feature_cols, config):
    """
    Create sequences for time-series models.
    
    Args:
        data: Preprocessed DataFrame
        feature_cols: Feature column names
        config: Configuration dictionary
        
    Returns:
        Train, validation, and test sequences
    """
    logger.info("=" * 80)
    logger.info("STEP 4: SEQUENCE GENERATION")
    logger.info("=" * 80)
    
    seq_gen = SequenceGenerator(
        lookback_window=config['data']['lookback_window'],
        prediction_horizon=config['data']['prediction_horizon']
    )
    
    X_train, X_val, X_test, y_train, y_val, y_test = seq_gen.create_sequences_from_dataframe(
        data,
        feature_cols,
        'target',
        train_ratio=config['preprocessing']['split']['train_ratio'],
        val_ratio=config['preprocessing']['split']['val_ratio'],
        test_ratio=config['preprocessing']['split']['test_ratio']
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_model(X_train, y_train, X_val, y_val, config):
    """
    Train LSTM model.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        config: Configuration dictionary
        
    Returns:
        Trained model
    """
    logger.info("=" * 80)
    logger.info("STEP 5: MODEL TRAINING")
    logger.info("=" * 80)
    
    if config['models']['lstm']['enabled']:
        logger.info("Training LSTM model...")
        lstm = LSTMModel(config=config['models']['lstm'])
        lstm.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        history = lstm.train(
            X_train, y_train,
            X_val, y_val,
            save_path=f"{config['paths']['models']}/lstm_best.h5"
        )
        
        return lstm
    
    return None


def main(args):
    """Main execution function."""
    # Setup logging
    setup_logging(args.config)
    
    logger.info("=" * 80)
    logger.info("STOCK MARKET PREDICTION SYSTEM")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    logger.info(f"Ticker: {config['data']['ticker']}")
    logger.info(f"Date range: {config['data']['start_date']} to {config['data']['end_date']}")
    
    if args.mode == 'train':
        # Full training pipeline
        import pandas as pd
        
        # Fetch and prepare data
        data, feature_engineer = fetch_and_prepare_data(config)
        
        # Get feature columns
        feature_cols = feature_engineer.get_feature_names(data)
        logger.info(f"Using {len(feature_cols)} features")
        
        # Preprocess data
        data_processed, preprocessor = preprocess_data(data, feature_cols, config)
        
        # Create sequences
        X_train, X_val, X_test, y_train, y_val, y_test = create_sequences(
            data_processed, feature_cols, config
        )
        
        # Train model
        model = train_model(X_train, y_train, X_val, y_val, config)
        
        # Evaluate on test set
        if model is not None:
            logger.info("=" * 80)
            logger.info("STEP 6: EVALUATION")
            logger.info("=" * 80)
            
            test_predictions = model.predict(X_test)
            
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            mse = mean_squared_error(y_test, test_predictions)
            mae = mean_absolute_error(y_test, test_predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, test_predictions)
            
            logger.info(f"Test RMSE: {rmse:.6f}")
            logger.info(f"Test MAE: {mae:.6f}")
            logger.info(f"Test R²: {r2:.6f}")
        
        logger.info("=" * 80)
        logger.info("TRAINING COMPLETE")
        logger.info("=" * 80)
    
    elif args.mode == 'predict':
        logger.info("Prediction mode - Loading saved model...")
        # TODO: Implement prediction mode
        logger.warning("Prediction mode not yet implemented")
    
    elif args.mode == 'backtest':
        logger.info("Backtesting mode...")
        # TODO: Implement backtesting
        logger.warning("Backtesting mode not yet implemented")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Market Prediction System")
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'predict', 'backtest'],
        default='train',
        help='Execution mode'
    )
    parser.add_argument(
        '--ticker',
        type=str,
        help='Stock ticker (overrides config)'
    )
    
    args = parser.parse_args()
    
    try:
        main(args)
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}", exc_info=True)
        sys.exit(1)
