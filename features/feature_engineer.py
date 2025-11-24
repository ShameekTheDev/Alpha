"""
Feature Engineering Module

Creates advanced features for machine learning models.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from config.logging_config import get_logger

logger = get_logger('data')


class FeatureEngineer:
    """
    Engineers features from stock data and technical indicators.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FeatureEngineer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or self._get_default_config()
        logger.info("FeatureEngineer initialized")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'lag_features': [1, 2, 3, 5, 10],
            'rolling_windows': [5, 10, 20],
            'rolling_stats': ['mean', 'std', 'min', 'max'],
            'rate_of_change': [1, 5, 10],
            'temporal': ['day_of_week', 'month', 'quarter']
        }
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create all engineered features.
        
        Args:
            df: DataFrame with stock data and technical indicators
            
        Returns:
            DataFrame with all features added
        """
        logger.info("Creating all engineered features")
        
        df = df.copy()
        
        # Ensure date is datetime
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        # Lag features
        df = self.create_lag_features(df)
        
        # Rolling statistics
        df = self.create_rolling_features(df)
        
        # Rate of change
        df = self.create_roc_features(df)
        
        # Volatility features
        df = self.create_volatility_features(df)
        
        # Temporal features
        df = self.create_temporal_features(df)
        
        # Price patterns
        df = self.create_price_patterns(df)
        
        # Volume features
        df = self.create_volume_features(df)
        
        logger.info(f"Feature engineering complete. Total columns: {len(df.columns)}")
        return df
    
    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create lagged price features.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with lag features added
        """
        df = df.copy()
        
        for lag in self.config['lag_features']:
            df[f'close_lag_{lag}'] = df['close'].shift(lag)
            df[f'volume_lag_{lag}'] = df['volume'].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling window statistics.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with rolling features added
        """
        df = df.copy()
        
        for window in self.config['rolling_windows']:
            for stat in self.config['rolling_stats']:
                if stat == 'mean':
                    df[f'close_rolling_mean_{window}'] = df['close'].rolling(window=window).mean()
                elif stat == 'std':
                    df[f'close_rolling_std_{window}'] = df['close'].rolling(window=window).std()
                elif stat == 'min':
                    df[f'close_rolling_min_{window}'] = df['close'].rolling(window=window).min()
                elif stat == 'max':
                    df[f'close_rolling_max_{window}'] = df['close'].rolling(window=window).max()
        
        return df
    
    def create_roc_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rate of change features.
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with ROC features added
        """
        df = df.copy()
        
        for period in self.config['rate_of_change']:
            df[f'price_roc_{period}'] = df['close'].pct_change(periods=period)
            df[f'volume_roc_{period}'] = df['volume'].pct_change(periods=period)
        
        return df
    
    def create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create volatility-based features.
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            DataFrame with volatility features added
        """
        df = df.copy()
        
        # Historical volatility (rolling std of returns)
        df['returns'] = df['close'].pct_change()
        
        for window in [5, 10, 20, 30]:
            df[f'volatility_{window}'] = df['returns'].rolling(window=window).std()
        
        # Intraday range
        df['intraday_range'] = (df['high'] - df['low']) / df['close']
        
        # Gap (difference between open and previous close)
        df['gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        return df
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features.
        
        Args:
            df: DataFrame with 'date' column
            
        Returns:
            DataFrame with temporal features added
        """
        df = df.copy()
        
        if 'date' not in df.columns:
            logger.warning("No 'date' column found, skipping temporal features")
            return df
        
        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Day of week (0 = Monday, 4 = Friday)
        df['day_of_week'] = df['date'].dt.dayofweek
        
        # Month (1-12)
        df['month'] = df['date'].dt.month
        
        # Quarter (1-4)
        df['quarter'] = df['date'].dt.quarter
        
        # Day of month
        df['day_of_month'] = df['date'].dt.day
        
        # Week of year
        df['week_of_year'] = df['date'].dt.isocalendar().week
        
        # Is month end
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        
        # Is quarter end
        df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
        
        return df
    
    def create_price_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create price pattern features.
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            DataFrame with pattern features added
        """
        df = df.copy()
        
        # Body size (close - open)
        df['candle_body'] = (df['close'] - df['open']) / df['open']
        
        # Upper shadow
        df['upper_shadow'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['close']
        
        # Lower shadow
        df['lower_shadow'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['close']
        
        # Bullish/Bearish candle
        df['is_bullish'] = (df['close'] > df['open']).astype(int)
        
        # Distance from moving averages (if they exist)
        if 'SMA_20' in df.columns:
            df['distance_from_sma20'] = (df['close'] - df['SMA_20']) / df['SMA_20']
        
        if 'EMA_20' in df.columns:
            df['distance_from_ema20'] = (df['close'] - df['EMA_20']) / df['EMA_20']
        
        return df
    
    def create_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create volume-based features.
        
        Args:
            df: DataFrame with volume data
            
        Returns:
            DataFrame with volume features added
        """
        df = df.copy()
        
        # Volume moving averages
        for window in [5, 10, 20]:
            df[f'volume_ma_{window}'] = df['volume'].rolling(window=window).mean()
        
        # Relative volume
        df['relative_volume'] = df['volume'] / df['volume'].rolling(window=20).mean()
        
        # Volume price trend
        df['volume_price_trend'] = ((df['close'] - df['close'].shift(1)) / df['close'].shift(1)) * df['volume']
        
        return df
    
    def create_target_variable(
        self,
        df: pd.DataFrame,
        target_type: str = 'regression',
        horizon: int = 1,
        threshold: float = 0.0
    ) -> pd.DataFrame:
        """
        Create target variable for prediction.
        
        Args:
            df: DataFrame with stock data
            target_type: 'regression' for price prediction or 'classification' for direction
            horizon: Number of days ahead to predict
            threshold: Threshold for classification (% change)
            
        Returns:
            DataFrame with target variable added
        """
        df = df.copy()
        
        if target_type == 'regression':
            # Predict future price
            df['target'] = df['close'].shift(-horizon)
            
        elif target_type == 'classification':
            # Predict direction (up/down)
            future_return = df['close'].pct_change(periods=horizon).shift(-horizon)
            df['target'] = (future_return > threshold).astype(int)
        
        else:
            raise ValueError(f"Unknown target_type: {target_type}")
        
        logger.info(f"Created {target_type} target variable with horizon={horizon}")
        return df
    
    def get_feature_names(self, df: pd.DataFrame, exclude_cols: Optional[List[str]] = None) -> List[str]:
        """
        Get list of feature column names.
        
        Args:
            df: DataFrame
            exclude_cols: Columns to exclude from features
            
        Returns:
            List of feature column names
        """
        if exclude_cols is None:
            exclude_cols = ['date', 'ticker', 'target', 'returns']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        return feature_cols


if __name__ == "__main__":
    # Example usage
    from data.data_fetcher import DataFetcher
    from features.technical_indicators import TechnicalIndicators
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Fetch data
    fetcher = DataFetcher()
    data = fetcher.fetch_stock_data("AAPL", "2023-01-01", "2024-12-31")
    
    # Add technical indicators
    ti = TechnicalIndicators()
    data = ti.calculate_all_indicators(data)
    
    # Engineer features
    fe = FeatureEngineer()
    data = fe.create_all_features(data)
    data = fe.create_target_variable(data, target_type='regression', horizon=1)
    
    print(f"\nTotal columns: {len(data.columns)}")
    print(f"\nColumn names: {data.columns.tolist()}")
    print(f"\nSample data:\n{data.tail()}")
    
    # Get feature names
    features = fe.get_feature_names(data)
    print(f"\nNumber of features: {len(features)}")
