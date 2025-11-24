"""
News Scraper Module

Scrapes financial news from various sources for sentiment analysis.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import time
from pathlib import Path
import pickle
import os
from config.logging_config import get_logger

logger = get_logger('data')


class NewsScraper:
    """
    Scrapes financial news articles from multiple sources.
    """
    
    def __init__(self, cache_dir: str = "data/cache/news"):
        """
        Initialize the NewsScraper.
        
        Args:
            cache_dir: Directory to store cached news data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.news_api_key = os.getenv('NEWS_API_KEY')
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        logger.info("NewsScraper initialized")
    
    def fetch_news(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        max_articles_per_day: int = 10,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Fetch news articles for a given ticker and date range.
        
        Args:
            ticker: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            max_articles_per_day: Maximum articles to fetch per day
            use_cache: Whether to use cached data
            
        Returns:
            DataFrame with columns: date, title, content, source, url
        """
        logger.info(f"Fetching news for {ticker} from {start_date} to {end_date}")
        
        # Check cache
        if use_cache:
            cached_news = self._load_from_cache(ticker, start_date, end_date)
            if cached_news is not None:
                logger.info(f"Loaded {len(cached_news)} articles from cache")
                return cached_news
        
        articles = []
        
        # Fetch from News API if available
        if self.news_api_key:
            try:
                news_api_articles = self._fetch_from_news_api(
                    ticker, start_date, end_date, max_articles_per_day
                )
                articles.extend(news_api_articles)
                logger.info(f"Fetched {len(news_api_articles)} articles from News API")
            except Exception as e:
                logger.error(f"Error fetching from News API: {str(e)}")
        
        # Fetch from Yahoo Finance
        try:
            yahoo_articles = self._fetch_from_yahoo_finance(ticker, max_articles_per_day)
            articles.extend(yahoo_articles)
            logger.info(f"Fetched {len(yahoo_articles)} articles from Yahoo Finance")
        except Exception as e:
            logger.error(f"Error fetching from Yahoo Finance: {str(e)}")
        
        # Convert to DataFrame
        if articles:
            df = pd.DataFrame(articles)
            df = self._deduplicate_articles(df)
            df = df.sort_values('date').reset_index(drop=True)
            
            # Save to cache
            self._save_to_cache(df, ticker, start_date, end_date)
            
            logger.info(f"Total unique articles: {len(df)}")
            return df
        else:
            logger.warning(f"No articles found for {ticker}")
            return pd.DataFrame(columns=['date', 'title', 'content', 'source', 'url'])
    
    def _fetch_from_news_api(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        max_articles: int
    ) -> List[Dict]:
        """
        Fetch news from News API.
        
        Args:
            ticker: Stock ticker
            start_date: Start date
            end_date: End date
            max_articles: Maximum number of articles
            
        Returns:
            List of article dictionaries
        """
        articles = []
        
        # Get company name for better search results
        company_names = {
            'AAPL': 'Apple',
            'GOOGL': 'Google',
            'MSFT': 'Microsoft',
            'TSLA': 'Tesla',
            'AMZN': 'Amazon',
            'META': 'Meta',
            'NVDA': 'NVIDIA'
        }
        
        query = company_names.get(ticker, ticker)
        
        url = "https://newsapi.org/v2/everything"
        params = {
            'q': query,
            'from': start_date,
            'to': end_date,
            'language': 'en',
            'sortBy': 'relevancy',
            'pageSize': min(max_articles, 100),
            'apiKey': self.news_api_key
        }
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            for article in data.get('articles', []):
                articles.append({
                    'date': pd.to_datetime(article['publishedAt']).date(),
                    'title': article.get('title', ''),
                    'content': article.get('description', '') or article.get('content', ''),
                    'source': article.get('source', {}).get('name', 'News API'),
                    'url': article.get('url', '')
                })
            
        except Exception as e:
            logger.error(f"News API request failed: {str(e)}")
        
        return articles
    
    def _fetch_from_yahoo_finance(
        self,
        ticker: str,
        max_articles: int
    ) -> List[Dict]:
        """
        Scrape news from Yahoo Finance.
        
        Args:
            ticker: Stock ticker
            max_articles: Maximum number of articles
            
        Returns:
            List of article dictionaries
        """
        articles = []
        url = f"https://finance.yahoo.com/quote/{ticker}/news"
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find news articles (structure may change, this is a basic approach)
            news_items = soup.find_all('h3', limit=max_articles)
            
            for item in news_items:
                try:
                    title_elem = item.find('a')
                    if title_elem:
                        title = title_elem.get_text(strip=True)
                        link = title_elem.get('href', '')
                        
                        # Make absolute URL
                        if link.startswith('/'):
                            link = f"https://finance.yahoo.com{link}"
                        
                        articles.append({
                            'date': datetime.now().date(),  # Yahoo doesn't always show dates
                            'title': title,
                            'content': title,  # Use title as content for now
                            'source': 'Yahoo Finance',
                            'url': link
                        })
                except Exception as e:
                    logger.debug(f"Error parsing article: {str(e)}")
                    continue
            
            # Rate limiting
            time.sleep(1)
            
        except Exception as e:
            logger.error(f"Yahoo Finance scraping failed: {str(e)}")
        
        return articles
    
    def _deduplicate_articles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate articles based on title similarity.
        
        Args:
            df: DataFrame with articles
            
        Returns:
            Deduplicated DataFrame
        """
        if df.empty:
            return df
        
        # Remove exact duplicates
        df = df.drop_duplicates(subset=['title'], keep='first')
        
        # Could add fuzzy matching here for similar titles
        
        return df
    
    def _get_cache_filename(self, ticker: str, start_date: str, end_date: str) -> Path:
        """Generate cache filename."""
        return self.cache_dir / f"news_{ticker}_{start_date}_{end_date}.pkl"
    
    def _save_to_cache(
        self,
        data: pd.DataFrame,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> None:
        """Save news data to cache."""
        cache_file = self._get_cache_filename(ticker, start_date, end_date)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved news to cache: {cache_file}")
        except Exception as e:
            logger.error(f"Failed to save news cache: {str(e)}")
    
    def _load_from_cache(
        self,
        ticker: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """Load news data from cache."""
        cache_file = self._get_cache_filename(ticker, start_date, end_date)
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            return data
        except Exception as e:
            logger.error(f"Failed to load news cache: {str(e)}")
            return None


if __name__ == "__main__":
    # Example usage
    from config.logging_config import setup_logging
    setup_logging()
    
    scraper = NewsScraper()
    
    # Fetch news for Apple
    news = scraper.fetch_news(
        ticker="AAPL",
        start_date="2024-01-01",
        end_date="2024-12-31",
        max_articles_per_day=5
    )
    
    print(f"\nFetched {len(news)} articles")
    if not news.empty:
        print(f"\nFirst few articles:\n{news.head()}")
        print(f"\nSources: {news['source'].value_counts()}")
