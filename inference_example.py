"""Example script for loading and using a trained model"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
import numpy as np
from src.utils.model_loader import ModelLoader
from src.data.data_loader import DataLoader
from src.visualization.plotter import StockPlotter
from configs.config import Config


def main():
    """
    Example of loading a trained model and making predictions
    """
    
    # Check if model exists
    if not Config.MODEL_SAVE_PATH.exists():
        print(f"Model not found at {Config.MODEL_SAVE_PATH}")
        print("Please train a model first by running: python main.py")
        return
    
    print("Loading trained model...")
    
    # Initialize model loader
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_loader = ModelLoader(Config.MODEL_SAVE_PATH)
    
    # Load the model
    model = model_loader.load_model(device)
    
    # Display model information
    info = model_loader.get_model_info()
    print(f"Model loaded successfully!")
    print(f"Model parameters: {info['parameters']:,}")
    
    if 'metrics' in info and info['metrics']:
        metrics = info['metrics']
        print(f"Training Performance:")
        print(f"  RMSE: {metrics.get('rmse', 'N/A'):.2f}")
        print(f"  MAE: {metrics.get('mae', 'N/A'):.2f}")
        print(f"  MAPE: {metrics.get('mape', 'N/A'):.2f}%")
    
    # Load test data for demonstration
    print("\\nLoading test data...")
    data_loader = DataLoader(sequence_length=Config.SEQUENCE_LENGTH)
    data = data_loader.load_data(Config.DATA_PATH)
    
    # Prepare data (same as training)
    X_train, y_train, X_test, y_test, scaler, dataset = data_loader.prepare_sequences(
        data, train_split=Config.TRAIN_SPLIT
    )
    
    print(f"Making predictions on {len(X_test)} test samples...")
    
    # Make predictions
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    predictions = model_loader.predict(X_test_tensor, device)
    
    print("Predictions completed!")
    
    # Visualize results
    print("Creating visualization...")
    plotter = StockPlotter()
    training_data_len = int(len(dataset) * Config.TRAIN_SPLIT)
    plotter.plot_predictions(data, training_data_len, predictions, 
                           "Loaded Model Predictions")
    
    # Show sample predictions
    print("\\nSample predictions (last 5):")
    for i in range(max(0, len(predictions) - 5), len(predictions)):
        actual = y_test[i] if i < len(y_test) else "N/A"
        pred = predictions[i][0] if predictions.ndim > 1 else predictions[i]
        print(f"  Sample {i+1}: Actual=${actual:.2f}, Predicted=${pred:.2f}")


if __name__ == "__main__":
    main()