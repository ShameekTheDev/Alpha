"""
LSTM Model Implementation

Long Short-Term Memory neural network for stock price prediction.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input, Attention
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from typing import Tuple, Optional, Dict
from pathlib import Path
from config.logging_config import get_logger

logger = get_logger('training')


class LSTMModel:
    """
    LSTM model for stock price prediction.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize LSTM model.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or self._get_default_config()
        self.model = None
        self.history = None
        logger.info("LSTMModel initialized")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'architecture': {
                'layers': [128, 64, 32],
                'dropout': 0.2,
                'bidirectional': False,
                'attention': False
            },
            'training': {
                'optimizer': 'adam',
                'learning_rate': 0.001,
                'batch_size': 32,
                'epochs': 100,
                'validation_split': 0.15
            },
            'callbacks': {
                'early_stopping': {
                    'patience': 15,
                    'monitor': 'val_loss',
                    'restore_best_weights': True
                },
                'reduce_lr': {
                    'patience': 5,
                    'factor': 0.5,
                    'min_lr': 0.00001
                },
                'model_checkpoint': {
                    'save_best_only': True,
                    'monitor': 'val_loss'
                }
            }
        }
    
    def build_model(
        self,
        input_shape: Tuple[int, int],
        output_dim: int = 1
    ) -> Model:
        """
        Build LSTM model architecture.
        
        Args:
            input_shape: Shape of input (timesteps, features)
            output_dim: Dimension of output
            
        Returns:
            Compiled Keras model
        """
        logger.info(f"Building LSTM model with input shape {input_shape}")
        
        arch_config = self.config['architecture']
        layers_units = arch_config['layers']
        dropout_rate = arch_config['dropout']
        use_bidirectional = arch_config['bidirectional']
        use_attention = arch_config['attention']
        
        # Input layer
        inputs = Input(shape=input_shape)
        x = inputs
        
        # LSTM layers
        for i, units in enumerate(layers_units):
            return_sequences = (i < len(layers_units) - 1) or use_attention
            
            lstm_layer = LSTM(units, return_sequences=return_sequences)
            
            if use_bidirectional:
                x = Bidirectional(lstm_layer)(x)
            else:
                x = lstm_layer(x)
            
            x = Dropout(dropout_rate)(x)
        
        # Attention mechanism (optional)
        if use_attention:
            attention_layer = Attention()
            x = attention_layer([x, x])
            x = tf.keras.layers.GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = Dense(16, activation='relu')(x)
        x = Dropout(dropout_rate)(x)
        
        # Output layer
        outputs = Dense(output_dim)(x)
        
        # Create model
        model = Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        train_config = self.config['training']
        optimizer = keras.optimizers.Adam(learning_rate=train_config['learning_rate'])
        
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        
        logger.info(f"Model built with {model.count_params()} parameters")
        logger.info(f"\n{model.summary()}")
        
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        save_path: str = "saved_models/lstm_model.h5"
    ) -> Dict:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            save_path: Path to save best model
            
        Returns:
            Training history dictionary
        """
        if self.model is None:
            self.build_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        logger.info(f"Starting training with {len(X_train)} samples")
        
        # Prepare callbacks
        callbacks = self._get_callbacks(save_path)
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train model
        train_config = self.config['training']
        
        history = self.model.fit(
            X_train, y_train,
            batch_size=train_config['batch_size'],
            epochs=train_config['epochs'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history.history
        
        logger.info("Training completed")
        return self.history
    
    def _get_callbacks(self, save_path: str) -> list:
        """
        Create training callbacks.
        
        Args:
            save_path: Path to save model
            
        Returns:
            List of callbacks
        """
        callbacks = []
        
        # Create save directory
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Early stopping
        es_config = self.config['callbacks']['early_stopping']
        early_stopping = EarlyStopping(
            monitor=es_config['monitor'],
            patience=es_config['patience'],
            restore_best_weights=es_config['restore_best_weights'],
            verbose=1
        )
        callbacks.append(early_stopping)
        
        # Reduce learning rate
        rlr_config = self.config['callbacks']['reduce_lr']
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=rlr_config['factor'],
            patience=rlr_config['patience'],
            min_lr=rlr_config['min_lr'],
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Model checkpoint
        mc_config = self.config['callbacks']['model_checkpoint']
        model_checkpoint = ModelCheckpoint(
            save_path,
            monitor=mc_config['monitor'],
            save_best_only=mc_config['save_best_only'],
            verbose=1
        )
        callbacks.append(model_checkpoint)
        
        return callbacks
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not built or loaded")
        
        predictions = self.model.predict(X)
        return predictions
    
    def save_model(self, save_path: str) -> None:
        """
        Save model to disk.
        
        Args:
            save_path: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path: str) -> None:
        """
        Load model from disk.
        
        Args:
            load_path: Path to load model from
        """
        self.model = keras.models.load_model(load_path)
        logger.info(f"Model loaded from {load_path}")


if __name__ == "__main__":
    # Example usage
    from config.logging_config import setup_logging
    
    setup_logging()
    
    # Create dummy data
    X_train = np.random.randn(1000, 60, 50)  # 1000 samples, 60 timesteps, 50 features
    y_train = np.random.randn(1000, 1)
    X_val = np.random.randn(200, 60, 50)
    y_val = np.random.randn(200, 1)
    
    # Create and train model
    lstm = LSTMModel()
    lstm.build_model(input_shape=(60, 50))
    
    print("\nModel architecture created")
    print(f"Total parameters: {lstm.model.count_params()}")
    
    # Train (with small epochs for demo)
    config = lstm.config
    config['training']['epochs'] = 2
    lstm.config = config
    
    history = lstm.train(X_train, y_train, X_val, y_val)
    
    # Make predictions
    predictions = lstm.predict(X_val)
    print(f"\nPredictions shape: {predictions.shape}")
