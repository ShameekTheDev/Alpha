"""
Evaluation Metrics Module

Calculates various metrics for model evaluation.
"""

import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from typing import Dict, Tuple
from config.logging_config import get_logger

logger = get_logger('evaluation')


class MetricsCalculator:
    """
    Calculates evaluation metrics for predictions.
    """
    
    def __init__(self):
        """Initialize MetricsCalculator."""
        logger.info("MetricsCalculator initialized")
    
    def calculate_regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        # Flatten arrays if needed
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        
        # MAPE (avoid division by zero)
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else np.inf
        
        # R² score
        r2 = r2_score(y_true, y_pred)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }
        
        logger.info(f"Regression metrics: RMSE={rmse:.6f}, MAE={mae:.6f}, MAPE={mape:.2f}%, R²={r2:.6f}")
        
        return metrics
    
    def calculate_directional_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        threshold: float = 0.0
    ) -> float:
        """
        Calculate directional accuracy (did we predict the direction correctly?).
        
        Args:
            y_true: True values
            y_pred: Predicted values
            threshold: Threshold for direction change
            
        Returns:
            Directional accuracy (0-1)
        """
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        # Calculate directions
        true_direction = (y_true > threshold).astype(int)
        pred_direction = (y_pred > threshold).astype(int)
        
        # Calculate accuracy
        accuracy = accuracy_score(true_direction, pred_direction)
        
        logger.info(f"Directional accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return accuracy
    
    def calculate_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of metrics
        """
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        
        metrics = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        }
        
        logger.info(f"Classification metrics: Accuracy={accuracy:.4f}, Precision={precision:.4f}, "
                   f"Recall={recall:.4f}, F1={f1:.4f}")
        
        return metrics
    
    def calculate_trading_metrics(
        self,
        returns: np.ndarray,
        risk_free_rate: float = 0.02
    ) -> Dict[str, float]:
        """
        Calculate trading performance metrics.
        
        Args:
            returns: Array of returns
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary of trading metrics
        """
        returns = returns.flatten()
        
        # Cumulative returns
        cumulative_returns = np.cumprod(1 + returns) - 1
        total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0
        
        # Sharpe ratio (annualized)
        if len(returns) > 0 and np.std(returns) > 0:
            sharpe_ratio = (np.mean(returns) - risk_free_rate / 252) / np.std(returns) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0
        
        # Win rate
        win_rate = np.sum(returns > 0) / len(returns) if len(returns) > 0 else 0
        
        metrics = {
            'Total_Return': total_return,
            'Sharpe_Ratio': sharpe_ratio,
            'Max_Drawdown': max_drawdown,
            'Win_Rate': win_rate
        }
        
        logger.info(f"Trading metrics: Return={total_return:.4f}, Sharpe={sharpe_ratio:.4f}, "
                   f"Max DD={max_drawdown:.4f}, Win Rate={win_rate:.4f}")
        
        return metrics
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        returns: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Calculate all available metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            returns: Trading returns (optional)
            
        Returns:
            Dictionary of all metrics
        """
        all_metrics = {}
        
        # Regression metrics
        all_metrics.update(self.calculate_regression_metrics(y_true, y_pred))
        
        # Directional accuracy
        all_metrics['Directional_Accuracy'] = self.calculate_directional_accuracy(y_true, y_pred)
        
        # Trading metrics (if returns provided)
        if returns is not None:
            all_metrics.update(self.calculate_trading_metrics(returns))
        
        return all_metrics


if __name__ == "__main__":
    # Example usage
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Create dummy data
    y_true = np.array([100, 102, 101, 105, 103, 107, 110])
    y_pred = np.array([101, 103, 100, 106, 104, 108, 109])
    
    # Calculate metrics
    calculator = MetricsCalculator()
    
    print("\n" + "="*60)
    print("REGRESSION METRICS")
    print("="*60)
    reg_metrics = calculator.calculate_regression_metrics(y_true, y_pred)
    for metric, value in reg_metrics.items():
        print(f"{metric}: {value:.6f}")
    
    print("\n" + "="*60)
    print("DIRECTIONAL ACCURACY")
    print("="*60)
    dir_acc = calculator.calculate_directional_accuracy(y_true, y_pred)
    print(f"Directional Accuracy: {dir_acc:.4f}")
    
    print("\n" + "="*60)
    print("TRADING METRICS")
    print("="*60)
    returns = np.array([0.02, 0.01, -0.01, 0.04, -0.02, 0.04, 0.03])
    trading_metrics = calculator.calculate_trading_metrics(returns)
    for metric, value in trading_metrics.items():
        print(f"{metric}: {value:.6f}")
