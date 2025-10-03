"""Model loading and inference utilities"""

import torch
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from src.models.lstm_attention import LSTMModel


class ModelLoader:
    """
    Utility class for loading trained models and making predictions
    """
    
    def __init__(self, model_path):
        """
        Initialize model loader
        
        Args:
            model_path (str or Path): Path to the saved model
        """
        self.model_path = Path(model_path)
        self.model = None
        self.config = None
        self.metrics = None
        self.scaler = None
        
    def load_model(self, device='cpu'):
        """
        Load the trained model
        
        Args:
            device (str): Device to load model on
            
        Returns:
            LSTMModel: Loaded model
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=device)
        
        # Extract configuration
        self.config = checkpoint['config']
        self.metrics = checkpoint.get('metrics', {})
        
        # Initialize model with saved configuration
        self.model = LSTMModel(
            input_size=self.config['INPUT_SIZE'],
            hidden_size=self.config['HIDDEN_SIZE'],
            num_heads=self.config['NUM_HEADS'],
            dropout=self.config['DROPOUT']
        )
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        # Restore scaler if available
        if 'scaler_mean' in checkpoint and 'scaler_scale' in checkpoint:
            self.scaler = StandardScaler()
            self.scaler.mean_ = checkpoint['scaler_mean']
            self.scaler.scale_ = checkpoint['scaler_scale']
        
        return self.model
    
    def predict(self, X, device='cpu'):
        """
        Make predictions using the loaded model
        
        Args:
            X (np.ndarray or torch.Tensor): Input data
            device (str): Device to use for prediction
            
        Returns:
            np.ndarray: Predictions
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Convert to tensor if needed
        if isinstance(X, np.ndarray):
            X = torch.FloatTensor(X)
        
        X = X.to(device)
        
        with torch.no_grad():
            predictions = self.model(X)
            predictions = predictions.cpu().numpy()
        
        # Inverse transform if scaler is available
        if self.scaler is not None:
            predictions = self.scaler.inverse_transform(predictions)
        
        return predictions
    
    def get_model_info(self):
        """
        Get information about the loaded model
        
        Returns:
            dict: Model information
        """
        if self.config is None:
            return {"error": "Model not loaded"}
        
        info = {
            "model_config": self.config,
            "metrics": self.metrics,
            "parameters": sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }
        
        return info


def load_and_predict(model_path, X, device='cpu'):
    """
    Convenience function to load model and make predictions
    
    Args:
        model_path (str): Path to saved model
        X (np.ndarray): Input data
        device (str): Device to use
        
    Returns:
        np.ndarray: Predictions
    """
    loader = ModelLoader(model_path)
    loader.load_model(device)
    return loader.predict(X, device)