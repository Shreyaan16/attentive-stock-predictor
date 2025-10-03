"""Main training script for LSTM stock prediction model"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

import torch
from src.utils.device import get_device
from src.data.data_loader import DataLoader
from src.models.lstm_attention import LSTMModel
from src.training.trainer import Trainer
from src.visualization.plotter import StockPlotter
from src.utils.metrics import calculate_metrics
from configs.config import Config
import matplotlib.pyplot as plt

def main():
    """Main training function"""
    
    # Initialize configuration
    Config.create_directories()
    
    # Set device
    device = get_device()
    
    # Initialize components
    data_loader = DataLoader(sequence_length=Config.SEQUENCE_LENGTH)
    plotter = StockPlotter()
    
    # Load and prepare data
    print("Loading data...")
    data = data_loader.load_data(Config.DATA_PATH)
    
    # Plot initial data exploration
    print("Creating data visualizations...")
    stock_data = plotter.plot_stock_data(data, "Microsoft Stock Data Analysis")
    plt.savefig(Config.PLOTS_SAVE_PATH / "stock_data_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot correlation heatmap
    numeric_data = data.select_dtypes(include=["int64", "float64"])
    correlation_map = plotter.plot_correlation_heatmap(numeric_data)
    plt.savefig(Config.PLOTS_SAVE_PATH / "correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Prepare sequences
    print("Preparing training sequences...")
    X_train, y_train, X_test, y_test, scaler, dataset = data_loader.prepare_sequences(
        data, train_split=Config.TRAIN_SPLIT
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    
    # Create data loaders
    train_loader = data_loader.create_data_loaders(
        X_train, y_train, batch_size=Config.BATCH_SIZE, device=device
    )
    
    # Initialize model
    print("Initializing model...")
    model = LSTMModel(
        input_size=Config.INPUT_SIZE,
        hidden_size=Config.HIDDEN_SIZE,
        num_heads=Config.NUM_HEADS,
        dropout=Config.DROPOUT
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Initialize trainer
    trainer = Trainer(model, device=device, learning_rate=Config.LEARNING_RATE)
    
    # Train model
    print("Starting training...")
    train_losses = trainer.train(train_loader, epochs=Config.EPOCHS)
    
    # Plot training loss
    plotter.plot_training_loss(train_losses)
    plt.savefig(Config.PLOTS_SAVE_PATH / "training_loss.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Make predictions on test data
    print("Making predictions...")
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    predictions = trainer.predict(X_test_tensor)
    
    # Inverse transform predictions
    predictions = scaler.inverse_transform(predictions)
    
    # Calculate metrics
    # Ensure y_test and predictions have the same length
    min_length = min(len(y_test), len(predictions))
    y_test_aligned = y_test[:min_length]
    predictions_aligned = predictions[:min_length]
    
    metrics = calculate_metrics(y_test_aligned, predictions_aligned)
    print("\nModel Performance:")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    
    # Plot predictions
    training_data_len = int(len(dataset) * Config.TRAIN_SPLIT)
    plotter.plot_predictions(data, training_data_len, predictions)
    plt.savefig(Config.PLOTS_SAVE_PATH / "predictions.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nAll plots saved to {Config.PLOTS_SAVE_PATH}")
    
    # Save model
    # Create a serializable config dictionary
    config_dict = {
        'SEQUENCE_LENGTH': Config.SEQUENCE_LENGTH,
        'TRAIN_SPLIT': Config.TRAIN_SPLIT,
        'INPUT_SIZE': Config.INPUT_SIZE,
        'HIDDEN_SIZE': Config.HIDDEN_SIZE,
        'NUM_HEADS': Config.NUM_HEADS,
        'DROPOUT': Config.DROPOUT,
        'BATCH_SIZE': Config.BATCH_SIZE,
        'LEARNING_RATE': Config.LEARNING_RATE,
        'EPOCHS': Config.EPOCHS,
        'DEVICE': Config.DEVICE
    }
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config_dict,
        'metrics': metrics,
        'scaler_mean': scaler.mean_,
        'scaler_scale': scaler.scale_
    }, Config.MODEL_SAVE_PATH)
    print(f"Model saved to {Config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()