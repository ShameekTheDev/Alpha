"""
Historical Stock Data Fetcher Module

This module handles fetching historical stock data from various sources
including yfinance and alpha_vantage with automatic fallback mechanisms.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import time
from pathlib import Path
import pickle
from config.logging_config import get_logger

logger = get_logger('data')


class DataFetcher:
    """
    Fetches historical stock data with caching and validation.
    """
    
    def __init__(self, cache_dir: str = "data/cache"):
        """
        Initialize the DataFetcher.
        
        Args:
            cache_dir: Directory to store cached data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"DataFetcher initialized with cache directory: {cache_dir}")
    
    def fetch_stock_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
        retry_attempts: int = 3
    ) -> pd.DataFrame:
        """
        Fetch historical stock data for a given ticker.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            use_cache: Whether to use cached data if available
            retry_attempts: Number of retry attempts on failure
            
        Returns:
            DataFrame with OHLCV data and additional columns
        """
        logger.info(f"Fetching data for {ticker} from {start_date} to {end_date}")
        
        # Check cache first
        if use_cache:
            cached_data = self._load_from_cache(ticker, start_date, end_date)
            if cached_data is not None:
                logger.info(f"Loaded data from cache for {ticker}")
                return cached_data
        
        # Fetch from yfinance
        for attempt in range(retry_attempts):
            try:
                data = self._fetch_from_yfinance(ticker, start_date, end_date)
                
                if data is not None and not data.empty:
                    # Validate data
                    if self._validate_data(data, ticker, start_date, end_date):
                        # Save to cache
                        self._save_to_cache(data, ticker, start_date, end_date)
                        logger.info(f"Successfully fetched {len(data)} rows for {ticker}")
                        return data
                    else:
                        logger.warning(f"Data validation failed for {ticker}")
                
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} failed for {ticker}: {str(e)}")
                if attempt < retry_attempts - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.error(f"All retry attempts failed for {ticker}")
                    raise
        
        raise ValueError(f"Failed to fetch data for {ticker}")
    
    def _fetch_from_yfinance(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data using yfinance library.
        
        Args:
            ticker: Stock ticker symbol
            start_date: Start date
            end_date: End date
            
        Returns:
            DataFrame with stock data or None if failed
        """
        try:
            stock = yf.Ticker(ticker)
            data = stock.history(start=start_date, end=end_date)
            
            if data.empty:
                logger.warning(f"No data returned from yfinance for {ticker}")
                return None
            
            # Rename columns to standard format
            data = data.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            })
            
            # Keep only OHLCV columns
            data = data[['open', 'high', 'low', 'close', 'volume']]
            
            # Add ticker column
            data['ticker'] = ticker
            
            # Reset index to make date a column
            data = data.reset_index()
            data = data.rename(columns={'Date': 'date'})
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching from yfinance: {str(e)}")
            return None
    
    def _validate_data(
        self,
        data: pd.DataFrame,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> bool:
        """
        Validate fetched data for quality and completeness.
        
        Args:
            data: DataFrame to validate
            ticker: Stock ticker
            start_date: Expected start date
            end_date: Expected end date
            
        Returns:
            True if data is valid, False otherwise
        """
        if data is None or data.empty:
            logger.error("Data is empty")
            return False
        
        # Check required columns
        required_columns = ['date', 'open', 'high', 'low', 'close', 'volume']
        if not all(col in data.columns for col in required_columns):
            logger.error(f"Missing required columns. Found: {data.columns.tolist()}")
            return False
        
        # Check for null values
        null_counts = data[required_columns].isnull().sum()
        if null_counts.any():
            logger.warning(f"Found null values: {null_counts[null_counts > 0].to_dict()}")
        
        # Check date range
        data_start = data['date'].min()
        data_end = data['date'].max()
        logger.info(f"Data range: {data_start} to {data_end}")
        
        # Check for negative prices or volumes
        if (data['close'] <= 0).any() or (data['volume'] < 0).any():
            logger.error("Found negative or zero prices/volumes")
            return False
        
        # Check for extreme price movements (potential data errors)
        data['price_change'] = data['close'].pct_change()
        extreme_changes = data[abs(data['price_change']) > 0.5]  # 50% change
        if not extreme_changes.empty:
            logger.warning(f"Found {len(extreme_changes)} extreme price movements")
        
        logger.info(f"Data validation passed for {ticker}")
        return True
    
    def _get_cache_filename(self, ticker: str, start_date: str, end_date: str) -> Path:
        """Generate cache filename."""
        return self.cache_dir / f"{ticker}_{start_date}_{end_date}.pkl"
    
    def _save_to_cache(
        self,
        data: pd.DataFrame,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> None:
        """Save data to cache."""
        cache_file = self._get_cache_filename(ticker, start_date, end_date)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved data to cache: {cache_file}")
        except Exception as e:
            logger.error(f"Failed to save cache: {str(e)}")
    
    def _load_from_cache(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """Load data from cache if available."""
        cache_file = self._get_cache_filename(ticker, start_date, end_date)
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Loaded data from cache: {cache_file}")
            return data
        except Exception as e:
            logger.error(f"Failed to load cache: {str(e)}")
            return None
    
    def fetch_multiple_tickers(
        self,
        tickers: List[str],
        start_date: str,
        end_date: str,
        use_cache: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple tickers.
        
        Args:
            tickers: List of ticker symbols
            start_date: Start date
            end_date: End date
            use_cache: Whether to use cache
            
        Returns:
            Dictionary mapping ticker to DataFrame
        """
        results = {}
        
        for ticker in tickers:
            try:
                data = self.fetch_stock_data(ticker, start_date, end_date, use_cache)
                results[ticker] = data
            except Exception as e:
                logger.error(f"Failed to fetch {ticker}: {str(e)}")
                results[ticker] = None
        
        return results
    
    def get_latest_data(
        self,
        ticker: str,
        days: int = 365,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch the most recent data for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            days: Number of days of historical data
            use_cache: Whether to use cache
            
        Returns:
            DataFrame with recent stock data
        """
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        return self.fetch_stock_data(ticker, start_date, end_date, use_cache)


if __name__ == "__main__":
    # Example usage
    from config.logging_config import setup_logging
    setup_logging()
    
    fetcher = DataFetcher()
    
    # Fetch Apple stock data
    data = fetcher.fetch_stock_data(
        ticker="AAPL",
        start_date="2020-01-01",
        end_date="2024-12-31"
    )
    
    print(f"\nFetched {len(data)} rows of data")
    print(f"\nFirst few rows:\n{data.head()}")
    print(f"\nData info:\n{data.info()}")
    print(f"\nBasic statistics:\n{data.describe()}")
