"""
Data Preprocessing Module

Handles data cleaning, normalization, and preparation for modeling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, Optional, Dict
import joblib
from pathlib import Path
from config.logging_config import get_logger

logger = get_logger('data')


class DataPreprocessor:
    """
    Preprocesses data for machine learning models.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize DataPreprocessor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or self._get_default_config()
        self.scalers = {}
        logger.info("DataPreprocessor initialized")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'scaler': {
                'price_data': 'MinMaxScaler',
                'technical_indicators': 'StandardScaler'
            },
            'missing_data': {
                'method': 'forward_fill',
                'max_consecutive_missing': 5
            },
            'outliers': {
                'method': 'iqr',
                'threshold': 3.0
            }
        }
    
    def preprocess(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline.
        
        Args:
            df: DataFrame to preprocess
            feature_cols: List of feature column names
            fit: Whether to fit scalers (True for training data)
            
        Returns:
            Preprocessed DataFrame
        """
        logger.info("Starting preprocessing pipeline")
        
        df = df.copy()
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Handle outliers
        df = self.handle_outliers(df, feature_cols)
        
        # Scale features
        df = self.scale_features(df, feature_cols, fit=fit)
        
        logger.info("Preprocessing complete")
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()
        
        method = self.config['missing_data']['method']
        max_consecutive = self.config['missing_data']['max_consecutive_missing']
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.any():
            logger.warning(f"Found missing values:\n{missing_counts[missing_counts > 0]}")
        
        if method == 'forward_fill':
            df = df.fillna(method='ffill', limit=max_consecutive)
            # Fill any remaining NaN with backward fill
            df = df.fillna(method='bfill')
            
        elif method == 'interpolate':
            df = df.interpolate(method='linear', limit=max_consecutive)
            df = df.fillna(method='bfill')
            
        elif method == 'drop':
            df = df.dropna()
        
        # Check if any NaN remain
        remaining_nan = df.isnull().sum().sum()
        if remaining_nan > 0:
            logger.warning(f"Still have {remaining_nan} NaN values after handling")
        
        return df
    
    def handle_outliers(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        method: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Detect and handle outliers.
        
        Args:
            df: DataFrame
            feature_cols: Columns to check for outliers
            method: Outlier detection method ('iqr', 'zscore', or None to skip)
            
        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()
        
        if method is None:
            method = self.config['outliers']['method']
        
        if method == 'iqr':
            for col in feature_cols:
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    # Cap outliers instead of removing
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        elif method == 'zscore':
            threshold = self.config['outliers']['threshold']
            for col in feature_cols:
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                    mean = df[col].mean()
                    std = df[col].std()
                    
                    if std > 0:
                        z_scores = np.abs((df[col] - mean) / std)
                        df.loc[z_scores > threshold, col] = mean
        
        return df
    
    def scale_features(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Scale features using configured scalers.
        
        Args:
            df: DataFrame
            feature_cols: Columns to scale
            fit: Whether to fit the scaler
            
        Returns:
            DataFrame with scaled features
        """
        df = df.copy()
        
        # Separate price and technical indicator columns
        price_cols = [col for col in feature_cols if any(
            x in col.lower() for x in ['close', 'open', 'high', 'low', 'price']
        )]
        
        other_cols = [col for col in feature_cols if col not in price_cols and col in df.columns]
        
        # Scale price columns
        if price_cols:
            scaler_type = self.config['scaler']['price_data']
            if fit:
                if scaler_type == 'MinMaxScaler':
                    self.scalers['price'] = MinMaxScaler()
                else:
                    self.scalers['price'] = StandardScaler()
                
                df[price_cols] = self.scalers['price'].fit_transform(df[price_cols])
            else:
                if 'price' in self.scalers:
                    df[price_cols] = self.scalers['price'].transform(df[price_cols])
        
        # Scale other columns
        if other_cols:
            scaler_type = self.config['scaler']['technical_indicators']
            if fit:
                if scaler_type == 'MinMaxScaler':
                    self.scalers['technical'] = MinMaxScaler()
                else:
                    self.scalers['technical'] = StandardScaler()
                
                df[other_cols] = self.scalers['technical'].fit_transform(df[other_cols])
            else:
                if 'technical' in self.scalers:
                    df[other_cols] = self.scalers['technical'].transform(df[other_cols])
        
        return df
    
    def inverse_transform_target(self, values: np.ndarray, scaler_name: str = 'price') -> np.ndarray:
        """
        Inverse transform scaled target values.
        
        Args:
            values: Scaled values
            scaler_name: Name of the scaler to use
            
        Returns:
            Original scale values
        """
        if scaler_name not in self.scalers:
            logger.warning(f"Scaler '{scaler_name}' not found")
            return values
        
        # Reshape if needed
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        
        return self.scalers[scaler_name].inverse_transform(values)
    
    def save_scalers(self, save_dir: str = "saved_models") -> None:
        """
        Save fitted scalers to disk.
        
        Args:
            save_dir: Directory to save scalers
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for name, scaler in self.scalers.items():
            file_path = save_path / f"scaler_{name}.pkl"
            joblib.dump(scaler, file_path)
            logger.info(f"Saved scaler '{name}' to {file_path}")
    
    def load_scalers(self, load_dir: str = "saved_models") -> None:
        """
        Load fitted scalers from disk.
        
        Args:
            load_dir: Directory to load scalers from
        """
        load_path = Path(load_dir)
        
        for scaler_file in load_path.glob("scaler_*.pkl"):
            name = scaler_file.stem.replace("scaler_", "")
            self.scalers[name] = joblib.load(scaler_file)
            logger.info(f"Loaded scaler '{name}' from {scaler_file}")


if __name__ == "__main__":
    # Example usage
    from data.data_fetcher import DataFetcher
    from features.technical_indicators import TechnicalIndicators
    from features.feature_engineer import FeatureEngineer
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Fetch and prepare data
    fetcher = DataFetcher()
    data = fetcher.fetch_stock_data("AAPL", "2023-01-01", "2024-12-31")
    
    ti = TechnicalIndicators()
    data = ti.calculate_all_indicators(data)
    
    fe = FeatureEngineer()
    data = fe.create_all_features(data)
    
    # Get feature columns
    feature_cols = fe.get_feature_names(data)
    
    # Preprocess
    preprocessor = DataPreprocessor()
    data_processed = preprocessor.preprocess(data, feature_cols, fit=True)
    
    print(f"\nPreprocessed data shape: {data_processed.shape}")
    print(f"\nSample:\n{data_processed[feature_cols[:5]].head()}")
