"""
Sequence Generator Module

Creates sliding window sequences for time-series models.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from config.logging_config import get_logger

logger = get_logger('data')


class SequenceGenerator:
    """
    Generates sequences for time-series prediction models.
    """
    
    def __init__(
        self,
        lookback_window: int = 60,
        prediction_horizon: int = 1
    ):
        """
        Initialize SequenceGenerator.
        
        Args:
            lookback_window: Number of time steps to look back
            prediction_horizon: Number of steps ahead to predict
        """
        self.lookback_window = lookback_window
        self.prediction_horizon = prediction_horizon
        logger.info(f"SequenceGenerator initialized with lookback={lookback_window}, horizon={prediction_horizon}")
    
    def create_sequences(
        self,
        data: np.ndarray,
        target: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create sequences from time-series data.
        
        Args:
            data: Feature data array (samples, features)
            target: Target data array (samples,) or None
            
        Returns:
            Tuple of (X_sequences, y_sequences) or (X_sequences, None)
        """
        X, y = [], []
        
        for i in range(self.lookback_window, len(data) - self.prediction_horizon + 1):
            # Input sequence
            X.append(data[i - self.lookback_window:i])
            
            # Target (if provided)
            if target is not None:
                y.append(target[i + self.prediction_horizon - 1])
        
        X = np.array(X)
        y = np.array(y) if target is not None else None
        
        logger.info(f"Created {len(X)} sequences with shape {X.shape}")
        if y is not None:
            logger.info(f"Target shape: {y.shape}")
        
        return X, y
    
    def split_sequences(
        self,
        X: np.ndarray,
        y: np.ndarray,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple:
        """
        Split sequences into train, validation, and test sets.
        Time-series aware split (no shuffling).
        
        Args:
            X: Feature sequences
            y: Target sequences
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
        
        n_samples = len(X)
        
        # Calculate split indices
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))
        
        # Split data
        X_train = X[:train_end]
        X_val = X[train_end:val_end]
        X_test = X[val_end:]
        
        y_train = y[:train_end]
        y_val = y[train_end:val_end]
        y_test = y[val_end:]
        
        logger.info(f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def create_sequences_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        target_col: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Tuple:
        """
        Create and split sequences directly from DataFrame.
        
        Args:
            df: DataFrame with features and target
            feature_cols: List of feature column names
            target_col: Target column name
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Remove rows with NaN in target
        df_clean = df.dropna(subset=[target_col])
        
        # Extract features and target
        features = df_clean[feature_cols].values
        target = df_clean[target_col].values
        
        # Create sequences
        X, y = self.create_sequences(features, target)
        
        # Split sequences
        return self.split_sequences(X, y, train_ratio, val_ratio, test_ratio)


if __name__ == "__main__":
    # Example usage
    from data.data_fetcher import DataFetcher
    from features.technical_indicators import TechnicalIndicators
    from features.feature_engineer import FeatureEngineer
    from preprocessing.data_cleaner import DataPreprocessor
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Fetch and prepare data
    fetcher = DataFetcher()
    data = fetcher.fetch_stock_data("AAPL", "2020-01-01", "2024-12-31")
    
    ti = TechnicalIndicators()
    data = ti.calculate_all_indicators(data)
    
    fe = FeatureEngineer()
    data = fe.create_all_features(data)
    data = fe.create_target_variable(data, target_type='regression', horizon=1)
    
    feature_cols = fe.get_feature_names(data)
    
    preprocessor = DataPreprocessor()
    data = preprocessor.preprocess(data, feature_cols, fit=True)
    
    # Create sequences
    seq_gen = SequenceGenerator(lookback_window=60, prediction_horizon=1)
    X_train, X_val, X_test, y_train, y_val, y_test = seq_gen.create_sequences_from_dataframe(
        data, feature_cols, 'target'
    )
    
    print(f"\nSequence shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")
