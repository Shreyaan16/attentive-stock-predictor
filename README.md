# LSTM Stock Price Forecasting with Attention

This project implements an LSTM model with multi-head attention for stock price prediction using PyTorch.

## Project Structure

```
lstm_forecasting/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Data loading and dataset classes
│   │   └── preprocessing.py    # Data preprocessing utilities
│   ├── models/
│   │   ├── __init__.py
│   │   └── lstm_attention.py   # LSTM model with attention
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # Training utilities
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── device.py           # Device management
│   │   ├── metrics.py          # Evaluation metrics
│   │   └── model_loader.py     # Model loading utilities
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── plotter.py          # Plotting utilities
│   └── __init__.py
├── configs/
│   └── config.py               # Configuration settings
├── notebooks/
│   ├── eda.ipynb              # Exploratory data analysis
│   └── lstm_attention.ipynb   # Original notebook
├── data/
│   └── MicrosoftStock.csv     # Stock data
├── main.py                    # Main training script
└── requirements.txt           # Dependencies
```

## Features

- **LSTM with Multi-Head Attention**: Advanced neural network architecture for time series prediction
- **Modular Design**: Clean separation of concerns with dedicated modules
- **Configuration Management**: Centralized configuration for easy parameter tuning
- **Comprehensive Visualization**: Data exploration and results plotting
- **GPU Support**: CUDA acceleration for faster training
- **Metrics Evaluation**: RMSE, MAE, and MAPE metrics

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the stock data in the `data/` folder

## Usage

### Training the Model

Run the main training script:
```bash
python main.py
```

This will:
1. Load and visualize the data
2. Prepare training sequences
3. Train the LSTM model with attention
4. Evaluate performance
5. Save the trained model

### Using Individual Modules

```python
from src.data.data_loader import DataLoader
from src.models.lstm_attention import LSTMModel
from src.training.trainer import Trainer

# Load data
data_loader = DataLoader()
data = data_loader.load_data('data/MicrosoftStock.csv')

# Initialize model
model = LSTMModel(input_size=1, hidden_size=64, num_heads=4)

# Train model
trainer = Trainer(model)
# ... training code
```

## Model Architecture

- **Input Layer**: Sequential stock price data (60-day windows)
- **LSTM Layers**: Two-layer LSTM for temporal feature extraction
- **Multi-Head Attention**: Self-attention mechanism for better feature weighting
- **Dense Layers**: Fully connected layers for final prediction
- **Output**: Single stock price prediction

## Configuration

Modify `configs/config.py` to adjust:
- Model hyperparameters (hidden size, attention heads, dropout)
- Training parameters (batch size, learning rate, epochs)
- Data parameters (sequence length, train/test split)

## Performance

The model tracks multiple metrics:
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

## Model Persistence

The trained model is automatically saved with:
- Model state dictionary
- Configuration parameters
- Training metrics
- Scaler parameters for data normalization

Load a saved model using:
```python
from src.utils.model_loader import ModelLoader

loader = ModelLoader('models/lstm_attention_model.pth')
model = loader.load_model(device='cuda')
predictions = loader.predict(X_test, device='cuda')
```

## Troubleshooting

### Length Mismatch Error
If you encounter `ValueError: Length of values does not match length of index`, this has been fixed in the current version by:
- Aligning test data preparation with prediction sequences
- Adding safety checks in data loading and plotting functions
- Ensuring consistent array lengths throughout the pipeline

### Pickle Error on Model Save
The `cannot pickle 'mappingproxy' object` error has been resolved by creating a serializable configuration dictionary instead of using `Config.__dict__`.

## Notebooks

- `notebooks/eda.ipynb`: Basic exploratory data analysis
- `notebooks/lstm_attention.ipynb`: Original development notebook with attention mechanism