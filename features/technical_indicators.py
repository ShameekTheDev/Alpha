"""
Technical Indicators Module

Calculates various technical indicators for stock price analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from config.logging_config import get_logger

logger = get_logger('data')


class TechnicalIndicators:
    """
    Calculates technical indicators for stock data.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize TechnicalIndicators.
        
        Args:
            config: Configuration dictionary for indicators
        """
        self.config = config or self._get_default_config()
        logger.info("TechnicalIndicators initialized")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration for indicators."""
        return {
            'moving_averages': {
                'sma': [10, 20, 50, 200],
                'ema': [10, 20, 50]
            },
            'rsi': {'period': 14},
            'macd': {'fast': 12, 'slow': 26, 'signal': 9},
            'bollinger_bands': {'period': 20, 'std': 2},
            'stochastic': {'k_period': 14, 'd_period': 3}
        }
    
    def calculate_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with all indicators added
        """
        logger.info("Calculating all technical indicators")
        
        df = df.copy()
        
        # Moving Averages
        df = self.calculate_moving_averages(df)
        
        # RSI
        df = self.calculate_rsi(df)
        
        # MACD
        df = self.calculate_macd(df)
        
        # Bollinger Bands
        df = self.calculate_bollinger_bands(df)
        
        # Stochastic Oscillator
        df = self.calculate_stochastic(df)
        
        # Volume Indicators
        df = self.calculate_obv(df)
        df = self.calculate_volume_roc(df)
        
        # Additional indicators
        df = self.calculate_atr(df)
        df = self.calculate_adx(df)
        
        logger.info(f"Calculated indicators. DataFrame now has {len(df.columns)} columns")
        return df
    
    def calculate_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Simple and Exponential Moving Averages.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with SMA and EMA columns added
        """
        df = df.copy()
        
        # Simple Moving Averages
        for period in self.config['moving_averages']['sma']:
            df[f'SMA_{period}'] = df['close'].rolling(window=period).mean()
        
        # Exponential Moving Averages
        for period in self.config['moving_averages']['ema']:
            df[f'EMA_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
        
        return df
    
    def calculate_rsi(self, df: pd.DataFrame, period: Optional[int] = None) -> pd.DataFrame:
        """
        Calculate Relative Strength Index.
        
        Args:
            df: DataFrame with 'close' column
            period: RSI period (default from config)
            
        Returns:
            DataFrame with RSI column added
        """
        df = df.copy()
        period = period or self.config['rsi']['period']
        
        # Calculate price changes
        delta = df['close'].diff()
        
        # Separate gains and losses
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        # Calculate RS and RSI
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        return df
    
    def calculate_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate MACD (Moving Average Convergence Divergence).
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with MACD, Signal, and Histogram columns
        """
        df = df.copy()
        
        fast = self.config['macd']['fast']
        slow = self.config['macd']['slow']
        signal = self.config['macd']['signal']
        
        # Calculate MACD line
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        
        # Calculate signal line
        df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        
        # Calculate histogram
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        return df
    
    def calculate_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Bollinger Bands.
        
        Args:
            df: DataFrame with 'close' column
            
        Returns:
            DataFrame with Bollinger Bands columns
        """
        df = df.copy()
        
        period = self.config['bollinger_bands']['period']
        std_dev = self.config['bollinger_bands']['std']
        
        # Calculate middle band (SMA)
        df['BB_Middle'] = df['close'].rolling(window=period).mean()
        
        # Calculate standard deviation
        rolling_std = df['close'].rolling(window=period).std()
        
        # Calculate upper and lower bands
        df['BB_Upper'] = df['BB_Middle'] + (rolling_std * std_dev)
        df['BB_Lower'] = df['BB_Middle'] - (rolling_std * std_dev)
        
        # Calculate bandwidth and %B
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        df['BB_PercentB'] = (df['close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        return df
    
    def calculate_stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Stochastic Oscillator.
        
        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            
        Returns:
            DataFrame with Stochastic %K and %D columns
        """
        df = df.copy()
        
        k_period = self.config['stochastic']['k_period']
        d_period = self.config['stochastic']['d_period']
        
        # Calculate %K
        low_min = df['low'].rolling(window=k_period).min()
        high_max = df['high'].rolling(window=k_period).max()
        
        df['Stoch_K'] = 100 * (df['close'] - low_min) / (high_max - low_min)
        
        # Calculate %D (SMA of %K)
        df['Stoch_D'] = df['Stoch_K'].rolling(window=d_period).mean()
        
        return df
    
    def calculate_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate On-Balance Volume.
        
        Args:
            df: DataFrame with 'close' and 'volume' columns
            
        Returns:
            DataFrame with OBV column
        """
        df = df.copy()
        
        # Calculate price direction
        price_change = df['close'].diff()
        
        # Calculate OBV
        obv = []
        obv_value = 0
        
        for i, change in enumerate(price_change):
            if pd.isna(change):
                obv.append(obv_value)
            elif change > 0:
                obv_value += df['volume'].iloc[i]
                obv.append(obv_value)
            elif change < 0:
                obv_value -= df['volume'].iloc[i]
                obv.append(obv_value)
            else:
                obv.append(obv_value)
        
        df['OBV'] = obv
        
        return df
    
    def calculate_volume_roc(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calculate Volume Rate of Change.
        
        Args:
            df: DataFrame with 'volume' column
            period: Period for ROC calculation
            
        Returns:
            DataFrame with Volume ROC column
        """
        df = df.copy()
        
        df['Volume_ROC'] = df['volume'].pct_change(periods=period) * 100
        
        return df
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calculate Average True Range (volatility indicator).
        
        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            period: ATR period
            
        Returns:
            DataFrame with ATR column
        """
        df = df.copy()
        
        # Calculate True Range
        df['H-L'] = df['high'] - df['low']
        df['H-PC'] = abs(df['high'] - df['close'].shift(1))
        df['L-PC'] = abs(df['low'] - df['close'].shift(1))
        
        df['TR'] = df[['H-L', 'H-PC', 'L-PC']].max(axis=1)
        
        # Calculate ATR
        df['ATR'] = df['TR'].rolling(window=period).mean()
        
        # Clean up temporary columns
        df = df.drop(['H-L', 'H-PC', 'L-PC', 'TR'], axis=1)
        
        return df
    
    def calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calculate Average Directional Index (trend strength).
        
        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            period: ADX period
            
        Returns:
            DataFrame with ADX, +DI, -DI columns
        """
        df = df.copy()
        
        # Calculate directional movement
        df['H-L'] = df['high'] - df['low']
        df['H-PC'] = abs(df['high'] - df['close'].shift(1))
        df['L-PC'] = abs(df['low'] - df['close'].shift(1))
        df['TR'] = df[['H-L', 'H-PC', 'L-PC']].max(axis=1)
        
        df['+DM'] = np.where(
            (df['high'] - df['high'].shift(1)) > (df['low'].shift(1) - df['low']),
            np.maximum(df['high'] - df['high'].shift(1), 0),
            0
        )
        
        df['-DM'] = np.where(
            (df['low'].shift(1) - df['low']) > (df['high'] - df['high'].shift(1)),
            np.maximum(df['low'].shift(1) - df['low'], 0),
            0
        )
        
        # Calculate smoothed values
        df['+DI'] = 100 * (df['+DM'].rolling(window=period).mean() / df['TR'].rolling(window=period).mean())
        df['-DI'] = 100 * (df['-DM'].rolling(window=period).mean() / df['TR'].rolling(window=period).mean())
        
        # Calculate DX and ADX
        df['DX'] = 100 * abs(df['+DI'] - df['-DI']) / (df['+DI'] + df['-DI'])
        df['ADX'] = df['DX'].rolling(window=period).mean()
        
        # Clean up temporary columns
        df = df.drop(['H-L', 'H-PC', 'L-PC', 'TR', '+DM', '-DM', 'DX'], axis=1)
        
        return df


if __name__ == "__main__":
    # Example usage
    from data.data_fetcher import DataFetcher
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Fetch sample data
    fetcher = DataFetcher()
    data = fetcher.fetch_stock_data("AAPL", "2023-01-01", "2024-12-31")
    
    # Calculate indicators
    ti = TechnicalIndicators()
    data_with_indicators = ti.calculate_all_indicators(data)
    
    print(f"\nOriginal columns: {data.columns.tolist()}")
    print(f"\nColumns after indicators: {data_with_indicators.columns.tolist()}")
    print(f"\nSample data:\n{data_with_indicators.tail()}")
    print(f"\nIndicator statistics:\n{data_with_indicators[['RSI', 'MACD', 'ADX']].describe()}")
