"""
Quick Start Example

This script demonstrates basic usage of the Stock Market Prediction System.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.logging_config import setup_logging
from data.data_fetcher import DataFetcher
from features.technical_indicators import TechnicalIndicators
from features.feature_engineer import FeatureEngineer
from preprocessing.data_cleaner import DataPreprocessor
from preprocessing.sequence_generator import SequenceGenerator
from models.lstm_model import LSTMModel
from evaluation.metrics import MetricsCalculator


def quick_start_example():
    """
    Quick start example demonstrating the basic workflow.
    """
    # Setup logging
    setup_logging()
    
    print("=" * 80)
    print("STOCK MARKET PREDICTION SYSTEM - QUICK START EXAMPLE")
    print("=" * 80)
    
    # Configuration
    TICKER = "AAPL"
    START_DATE = "2020-01-01"
    END_DATE = "2024-12-31"
    LOOKBACK_WINDOW = 60
    
    print(f"\n1. Fetching data for {TICKER}...")
    print(f"   Date range: {START_DATE} to {END_DATE}")
    
    # Fetch data
    fetcher = DataFetcher()
    data = fetcher.fetch_stock_data(TICKER, START_DATE, END_DATE)
    print(f"   ✓ Fetched {len(data)} days of data")
    
    # Calculate technical indicators
    print("\n2. Calculating technical indicators...")
    ti = TechnicalIndicators()
    data = ti.calculate_all_indicators(data)
    print(f"   ✓ Added technical indicators")
    
    # Engineer features
    print("\n3. Engineering features...")
    fe = FeatureEngineer()
    data = fe.create_all_features(data)
    data = fe.create_target_variable(data, target_type='regression', horizon=1)
    
    feature_cols = fe.get_feature_names(data)
    print(f"   ✓ Created {len(feature_cols)} features")
    
    # Preprocess data
    print("\n4. Preprocessing data...")
    preprocessor = DataPreprocessor()
    data_processed = preprocessor.preprocess(data, feature_cols, fit=True)
    print(f"   ✓ Data preprocessed and scaled")
    
    # Create sequences
    print("\n5. Creating sequences...")
    seq_gen = SequenceGenerator(lookback_window=LOOKBACK_WINDOW)
    X_train, X_val, X_test, y_train, y_val, y_test = seq_gen.create_sequences_from_dataframe(
        data_processed, feature_cols, 'target'
    )
    
    print(f"   ✓ Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Build and train model
    print("\n6. Building LSTM model...")
    config = {
        'architecture': {
            'layers': [64, 32],  # Smaller for quick demo
            'dropout': 0.2,
            'bidirectional': False,
            'attention': False
        },
        'training': {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 5  # Small number for demo
        },
        'callbacks': {
            'early_stopping': {
                'patience': 3,
                'monitor': 'val_loss',
                'restore_best_weights': True
            },
            'reduce_lr': {
                'patience': 2,
                'factor': 0.5,
                'min_lr': 0.00001
            },
            'model_checkpoint': {
                'save_best_only': True,
                'monitor': 'val_loss'
            }
        }
    }
    
    lstm = LSTMModel(config=config)
    lstm.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    
    print(f"   ✓ Model built with {lstm.model.count_params():,} parameters")
    
    print("\n7. Training model...")
    print("   (This may take a few minutes...)")
    
    history = lstm.train(
        X_train, y_train,
        X_val, y_val,
        save_path="saved_models/quick_start_model.h5"
    )
    
    print("   ✓ Training complete!")
    
    # Evaluate
    print("\n8. Evaluating model...")
    predictions = lstm.predict(X_test)
    
    calculator = MetricsCalculator()
    metrics = calculator.calculate_regression_metrics(y_test, predictions)
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    
    for metric, value in metrics.items():
        print(f"{metric:15s}: {value:.6f}")
    
    # Directional accuracy
    dir_acc = calculator.calculate_directional_accuracy(y_test, predictions)
    print(f"{'Directional Acc':15s}: {dir_acc:.4f} ({dir_acc*100:.2f}%)")
    
    print("\n" + "=" * 80)
    print("QUICK START COMPLETE!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Adjust hyperparameters in config/config.yaml")
    print("2. Run full training: python main.py --mode train")
    print("3. Experiment with different models and features")
    print("4. Add visualization and backtesting")
    
    return lstm, metrics


if __name__ == "__main__":
    try:
        model, metrics = quick_start_example()
        print("\n✓ Example completed successfully!")
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
