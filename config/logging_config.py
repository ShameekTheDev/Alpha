"""
Logging configuration for the Stock Market Prediction System.
"""

import logging
import os
from pathlib import Path
from typing import Optional
import yaml


def setup_logging(config_path: Optional[str] = None) -> None:
    """
    Set up logging configuration for the application.
    
    Args:
        config_path: Path to the configuration YAML file
    """
    # Load configuration
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    log_config = config.get('logging', {})
    
    # Create logs directory if it doesn't exist
    log_dir = Path(config.get('paths', {}).get('logs', 'logs'))
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Get logging level
    level = getattr(logging, log_config.get('level', 'INFO'))
    log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Configure root logger
    logging.basicConfig(
        level=level,
        format=log_format,
        handlers=[]
    )
    
    # Add console handler if enabled
    if log_config.get('console', {}).get('enabled', True):
        console_handler = logging.StreamHandler()
        console_level = getattr(logging, log_config.get('console', {}).get('level', 'INFO'))
        console_handler.setLevel(console_level)
        console_handler.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(console_handler)
    
    # Add file handlers
    log_files = log_config.get('files', {})
    for log_name, log_file in log_files.items():
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(log_format))
        
        # Create logger for specific module
        if log_name != 'main':
            logger = logging.getLogger(log_name)
            logger.addHandler(file_handler)
        else:
            logging.getLogger().addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.
    
    Args:
        name: Name of the module
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)
