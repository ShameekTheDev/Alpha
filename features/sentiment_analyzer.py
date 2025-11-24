"""
Sentiment Analyzer Module

Analyzes financial news sentiment using FinBERT model.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
import pickle
from config.logging_config import get_logger

logger = get_logger('data')


class SentimentAnalyzer:
    """
    Analyzes sentiment of financial news using FinBERT.
    """
    
    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        cache_dir: str = "data/cache/sentiment",
        device: Optional[str] = None,
        use_finbert: bool = False  # Changed default to False
    ):
        """
        Initialize SentimentAnalyzer.
        
        Args:
            model_name: Hugging Face model name
            cache_dir: Directory to cache sentiment scores
            device: Device to run model on ('cuda', 'cpu', or None for auto)
            use_finbert: Whether to use FinBERT model (requires transformers and torch)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.tokenizer = None
        
        # Only try to load FinBERT if explicitly requested
        if use_finbert:
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                import torch
                
                # Set device
                if device is None:
                    self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
                else:
                    self.device = device
                
                logger.info(f"Loading FinBERT model on {self.device}")
                
                # Load tokenizer and model
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.model.to(self.device)
                self.model.eval()
                
                logger.info("FinBERT model loaded successfully")
            except ImportError as e:
                logger.warning(f"FinBERT dependencies not installed: {str(e)}")
                logger.info("Install with: pip install transformers torch")
                logger.info("Falling back to simple sentiment analysis")
            except Exception as e:
                logger.error(f"Failed to load FinBERT model: {str(e)}")
                logger.warning("Falling back to simple sentiment analysis")
        else:
            logger.info("Using simple rule-based sentiment analysis")
            logger.info("To use FinBERT: pip install transformers torch, then set use_finbert=True")
    
    def analyze_news(
        self,
        news_df: pd.DataFrame,
        batch_size: int = 16,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Analyze sentiment of news articles.
        
        Args:
            news_df: DataFrame with 'date', 'title', 'content' columns
            batch_size: Batch size for model inference
            use_cache: Whether to use cached sentiment scores
            
        Returns:
            DataFrame with sentiment scores added
        """
        if news_df.empty:
            logger.warning("Empty news DataFrame provided")
            return news_df
        
        logger.info(f"Analyzing sentiment for {len(news_df)} articles")
        
        # Check cache
        cache_key = self._get_cache_key(news_df)
        if use_cache:
            cached_result = self._load_from_cache(cache_key)
            if cached_result is not None:
                logger.info("Loaded sentiment scores from cache")
                return cached_result
        
        df = news_df.copy()
        
        # Combine title and content for analysis
        df['text'] = df['title'].fillna('') + ' ' + df['content'].fillna('')
        
        if self.model is not None:
            # Use FinBERT for sentiment analysis
            sentiments = self._analyze_with_finbert(df['text'].tolist(), batch_size)
        else:
            # Fallback to simple sentiment
            sentiments = self._analyze_simple_sentiment(df['text'].tolist())
        
        # Add sentiment scores to DataFrame
        df['sentiment_score'] = [s['score'] for s in sentiments]
        df['sentiment_label'] = [s['label'] for s in sentiments]
        df['sentiment_positive'] = [s['positive'] for s in sentiments]
        df['sentiment_negative'] = [s['negative'] for s in sentiments]
        df['sentiment_neutral'] = [s['neutral'] for s in sentiments]
        
        # Drop temporary text column
        df = df.drop('text', axis=1)
        
        # Save to cache
        self._save_to_cache(df, cache_key)
        
        logger.info("Sentiment analysis completed")
        return df
    
    def _analyze_with_finbert(
        self,
        texts: List[str],
        batch_size: int
    ) -> List[Dict]:
        """
        Analyze sentiment using FinBERT model.
        
        Args:
            texts: List of text strings to analyze
            batch_size: Batch size for inference
            
        Returns:
            List of sentiment dictionaries
        """
        sentiments = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            try:
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                
                # Move to device
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Get predictions
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
                # Process predictions
                predictions = predictions.cpu().numpy()
                
                for pred in predictions:
                    # FinBERT outputs: [positive, negative, neutral]
                    positive, negative, neutral = pred
                    
                    # Calculate overall sentiment score (-1 to 1)
                    score = positive - negative
                    
                    # Determine label
                    if positive > negative and positive > neutral:
                        label = 'positive'
                    elif negative > positive and negative > neutral:
                        label = 'negative'
                    else:
                        label = 'neutral'
                    
                    sentiments.append({
                        'score': float(score),
                        'label': label,
                        'positive': float(positive),
                        'negative': float(negative),
                        'neutral': float(neutral)
                    })
            
            except Exception as e:
                logger.error(f"Error in batch sentiment analysis: {str(e)}")
                # Add neutral sentiment for failed batch
                for _ in batch_texts:
                    sentiments.append({
                        'score': 0.0,
                        'label': 'neutral',
                        'positive': 0.33,
                        'negative': 0.33,
                        'neutral': 0.34
                    })
        
        return sentiments
    
    def _analyze_simple_sentiment(self, texts: List[str]) -> List[Dict]:
        """
        Simple rule-based sentiment analysis (fallback).
        
        Args:
            texts: List of text strings
            
        Returns:
            List of sentiment dictionaries
        """
        # Simple positive and negative word lists
        positive_words = {
            'gain', 'gains', 'profit', 'profits', 'up', 'rise', 'rises', 'rising',
            'growth', 'increase', 'increases', 'strong', 'positive', 'beat',
            'outperform', 'surge', 'rally', 'bullish', 'upgrade', 'buy'
        }
        
        negative_words = {
            'loss', 'losses', 'down', 'fall', 'falls', 'falling', 'decline',
            'decrease', 'decreases', 'weak', 'negative', 'miss', 'underperform',
            'plunge', 'crash', 'bearish', 'downgrade', 'sell', 'risk'
        }
        
        sentiments = []
        
        for text in texts:
            text_lower = text.lower()
            words = text_lower.split()
            
            pos_count = sum(1 for word in words if word in positive_words)
            neg_count = sum(1 for word in words if word in negative_words)
            
            total = pos_count + neg_count
            
            if total == 0:
                score = 0.0
                label = 'neutral'
                positive = 0.33
                negative = 0.33
                neutral = 0.34
            else:
                score = (pos_count - neg_count) / total
                positive = pos_count / total
                negative = neg_count / total
                neutral = 1 - positive - negative
                
                if score > 0.2:
                    label = 'positive'
                elif score < -0.2:
                    label = 'negative'
                else:
                    label = 'neutral'
            
            sentiments.append({
                'score': score,
                'label': label,
                'positive': positive,
                'negative': negative,
                'neutral': neutral
            })
        
        return sentiments
    
    def aggregate_daily_sentiment(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate sentiment scores by date.
        
        Args:
            sentiment_df: DataFrame with 'date' and sentiment columns
            
        Returns:
            DataFrame with daily aggregated sentiment
        """
        if sentiment_df.empty:
            return pd.DataFrame(columns=['date', 'daily_sentiment', 'article_count'])
        
        # Ensure date is datetime
        sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
        
        # Aggregate by date
        daily_sentiment = sentiment_df.groupby('date').agg({
            'sentiment_score': 'mean',
            'sentiment_positive': 'mean',
            'sentiment_negative': 'mean',
            'sentiment_neutral': 'mean',
            'title': 'count'
        }).reset_index()
        
        daily_sentiment = daily_sentiment.rename(columns={
            'sentiment_score': 'daily_sentiment',
            'sentiment_positive': 'daily_positive',
            'sentiment_negative': 'daily_negative',
            'sentiment_neutral': 'daily_neutral',
            'title': 'article_count'
        })
        
        logger.info(f"Aggregated sentiment for {len(daily_sentiment)} days")
        return daily_sentiment
    
    def _get_cache_key(self, df: pd.DataFrame) -> str:
        """Generate cache key from DataFrame."""
        # Use hash of titles as cache key
        titles_hash = hash(tuple(df['title'].tolist()))
        return f"sentiment_{titles_hash}"
    
    def _save_to_cache(self, df: pd.DataFrame, cache_key: str) -> None:
        """Save sentiment results to cache."""
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(df, f)
            logger.info(f"Saved sentiment to cache: {cache_file}")
        except Exception as e:
            logger.error(f"Failed to save sentiment cache: {str(e)}")
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load sentiment results from cache."""
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        if not cache_file.exists():
            return None
        
        try:
            with open(cache_file, 'rb') as f:
                df = pickle.load(f)
            return df
        except Exception as e:
            logger.error(f"Failed to load sentiment cache: {str(e)}")
            return None


if __name__ == "__main__":
    # Example usage
    from data.news_scraper import NewsScraper
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Fetch news
    scraper = NewsScraper()
    news = scraper.fetch_news("AAPL", "2024-01-01", "2024-12-31", max_articles_per_day=5)
    
    if not news.empty:
        # Analyze sentiment
        analyzer = SentimentAnalyzer()
        news_with_sentiment = analyzer.analyze_news(news)
        
        print(f"\nNews with sentiment:\n{news_with_sentiment[['date', 'title', 'sentiment_score', 'sentiment_label']].head()}")
        
        # Aggregate daily
        daily_sentiment = analyzer.aggregate_daily_sentiment(news_with_sentiment)
        print(f"\nDaily sentiment:\n{daily_sentiment.head()}")
        print(f"\nSentiment statistics:\n{daily_sentiment['daily_sentiment'].describe()}")
    else:
        print("No news articles to analyze")
